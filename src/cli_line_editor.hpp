#pragma once

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#include <vector>

namespace n100_tui {

// Zero-dependency UTF-8 aware POSIX terminal line editor with:
//   - Up/Down history navigation (remembers unsent draft)
//   - Left/Right/Home/End/Backspace/Delete/Ctrl+U/Ctrl+W/Ctrl+A/Ctrl+E
//   - Seamless Bracketed Paste (\033[200~ ... \033[201~) for multi-line blocks
class LineEditor {
public:
    void add_history(const std::string &entry) {
        if (entry.empty()) return;
        // Skip duplicate of the immediately preceding entry
        if (!history_.empty() && history_.back() == entry) return;
        history_.push_back(entry);
        if (history_.size() > 200) history_.erase(history_.begin());
    }

    // Returns false on EOF (Ctrl+D on empty line or closed stdin).
    bool readline(const std::string &prompt_display, int prompt_visible_cols,
                  std::string &out, bool use_tty_raw,
                  const char *dim_col = "", const char *rst_col = "") {
        out.clear();
        if (!use_tty_raw || ::isatty(STDIN_FILENO) == 0) {
            std::printf("%s", prompt_display.c_str());
            std::fflush(stdout);
            if (!std::getline(std::cin, out)) return false;
            if (!out.empty() && out.back() == '\r') out.pop_back();
            return true;
        }

        struct RawTermGuard {
            termios orig{};
            bool ok = false;
            RawTermGuard() {
                if (::tcgetattr(STDIN_FILENO, &orig) == 0) {
                    termios raw = orig;
                    raw.c_lflag &= static_cast<tcflag_t>(~(ECHO | ICANON | IEXTEN));
                    raw.c_iflag &= static_cast<tcflag_t>(~(IXON | ICRNL));
                    raw.c_cc[VMIN] = 1;
                    raw.c_cc[VTIME] = 0;
                    if (::tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) == 0) ok = true;
                }
            }
            ~RawTermGuard() {
                if (ok) ::tcsetattr(STDIN_FILENO, TCSAFLUSH, &orig);
            }
        } raw_guard;

        if (!raw_guard.ok) {
            std::printf("%s", prompt_display.c_str());
            std::fflush(stdout);
            if (!std::getline(std::cin, out)) return false;
            if (!out.empty() && out.back() == '\r') out.pop_back();
            return true;
        }

        std::string buf;
        std::size_t cursor = 0; // byte offset in buf (always on UTF-8 codepoint boundary)
        int hist_idx = static_cast<int>(history_.size());
        std::string draft_saved;

        auto utf8_prev = [&](std::size_t pos) -> std::size_t {
            if (pos == 0) return 0;
            --pos;
            while (pos > 0 && (static_cast<unsigned char>(buf[pos]) & 0xC0u) == 0x80u) --pos;
            return pos;
        };
        auto utf8_next = [&](std::size_t pos) -> std::size_t {
            if (pos >= buf.size()) return buf.size();
            ++pos;
            while (pos < buf.size() && (static_cast<unsigned char>(buf[pos]) & 0xC0u) == 0x80u) ++pos;
            return pos;
        };
        auto utf8_cols = [](const std::string &s, std::size_t from, std::size_t to) -> int {
            int cols = 0;
            for (std::size_t i = from; i < to && i < s.size(); ++i) {
                const unsigned char b = static_cast<unsigned char>(s[i]);
                if ((b & 0xC0u) != 0x80u) ++cols;
            }
            return cols;
        };

        auto get_term_cols = []() -> int {
            winsize ws{};
            if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
                return static_cast<int>(ws.ws_col);
            }
            return 80;
        };

        int prev_cursor_row = 0;
        int prev_end_row = 0;

        auto move_to_bottom = [&]() {
            if (prev_end_row > prev_cursor_row) {
                std::printf("\033[%dB", prev_end_row - prev_cursor_row);
            }
            prev_cursor_row = prev_end_row;
        };

        auto redraw = [&]() {
            // Move cursor back to the first row of the current prompt and clear all wrapped rows below it
            if (prev_cursor_row > 0) {
                std::printf("\033[%dA", prev_cursor_row);
            }
            std::printf("\r\033[J");

            // For single-line display (replace embedded newlines/tabs with spaces so column math matches)
            std::string vis = buf;
            for (char &ch : vis) {
                if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
            }
            std::printf("%s%s", prompt_display.c_str(), vis.c_str());

            const int term_cols = get_term_cols();
            const int vis_cols = utf8_cols(vis, 0, vis.size());
            const int cursor_vis_cols = utf8_cols(vis, 0, cursor);
            const int total_cols = prompt_visible_cols + vis_cols;
            const int cursor_total_cols = prompt_visible_cols + cursor_vis_cols;

            // Resolve VT100/xterm pending-wrap when ending exactly on the rightmost column
            if (total_cols > 0 && (total_cols % term_cols) == 0) {
                std::printf("\r\n");
            }

            const int end_row = total_cols / term_cols;
            const int target_row = cursor_total_cols / term_cols;
            const int target_col = cursor_total_cols % term_cols;

            if (cursor < buf.size()) {
                if (end_row > target_row) {
                    std::printf("\033[%dA", end_row - target_row);
                }
                std::printf("\r");
                if (target_col > 0) {
                    std::printf("\033[%dC", target_col);
                }
            }

            prev_cursor_row = target_row;
            prev_end_row = end_row;
            std::fflush(stdout);
        };

        auto read_byte = [](unsigned char &ch) -> bool {
            while (true) {
                const ssize_t n = ::read(STDIN_FILENO, &ch, 1);
                if (n == 1) return true;
                if (n == 0) return false;
                if (errno == EINTR) return false;
                return false;
            }
        };

        redraw();

        unsigned char c = 0;
        while (read_byte(c)) {
            if (c == '\r' || c == '\n') {
                move_to_bottom();
                std::printf("\n");
                std::fflush(stdout);
                out = std::move(buf);
                return true;
            }
            if (c == 4) { // Ctrl+D
                if (buf.empty()) {
                    std::printf("\n");
                    std::fflush(stdout);
                    return false;
                }
                if (cursor < buf.size()) {
                    const std::size_t nxt = utf8_next(cursor);
                    buf.erase(cursor, nxt - cursor);
                    redraw();
                }
                continue;
            }
            if (c == 3) { // Ctrl+C
                if (!buf.empty()) {
                    move_to_bottom();
                    buf.clear();
                    cursor = 0;
                    hist_idx = static_cast<int>(history_.size());
                    std::printf("^C\n");
                    prev_cursor_row = 0;
                    prev_end_row = 0;
                    redraw();
                    continue;
                }
                std::printf("\n");
                std::fflush(stdout);
                return false;
            }
            if (c == 127 || c == 8) { // Backspace
                if (cursor > 0) {
                    const std::size_t prev = utf8_prev(cursor);
                    buf.erase(prev, cursor - prev);
                    cursor = prev;
                    redraw();
                }
                continue;
            }
            if (c == 1) { // Ctrl+A (Home)
                cursor = 0;
                redraw();
                continue;
            }
            if (c == 5) { // Ctrl+E (End)
                cursor = buf.size();
                redraw();
                continue;
            }
            if (c == 21) { // Ctrl+U (kill line before cursor)
                if (cursor > 0) {
                    buf.erase(0, cursor);
                    cursor = 0;
                    redraw();
                }
                continue;
            }
            if (c == 23) { // Ctrl+W (delete previous word)
                if (cursor > 0) {
                    std::size_t p = cursor;
                    while (p > 0 && buf[p - 1] == ' ') --p;
                    while (p > 0 && buf[p - 1] != ' ') p = utf8_prev(p);
                    buf.erase(p, cursor - p);
                    cursor = p;
                    redraw();
                }
                continue;
            }
            if (c == 12) { // Ctrl+L (clear screen)
                std::printf("\033[2J\033[H");
                prev_cursor_row = 0;
                prev_end_row = 0;
                redraw();
                continue;
            }
            if (c == 27) { // ESC sequence
                unsigned char s1 = 0;
                if (!read_byte(s1)) continue;
                if (s1 == '[' || s1 == 'O') {
                    std::string seq;
                    unsigned char s2 = 0;
                    while (read_byte(s2)) {
                        seq.push_back(static_cast<char>(s2));
                        if ((s2 >= 'A' && s2 <= 'Z') || (s2 >= 'a' && s2 <= 'z') || s2 == '~') break;
                        if (seq.size() >= 8) break;
                    }
                    if (seq == "A") { // Up arrow -> older history
                        if (!history_.empty() && hist_idx > 0) {
                            if (hist_idx == static_cast<int>(history_.size())) draft_saved = buf;
                            --hist_idx;
                            buf = history_[static_cast<std::size_t>(hist_idx)];
                            cursor = buf.size();
                            redraw();
                        }
                    } else if (seq == "B") { // Down arrow -> newer history
                        if (hist_idx < static_cast<int>(history_.size())) {
                            ++hist_idx;
                            buf = (hist_idx == static_cast<int>(history_.size()))
                                      ? draft_saved
                                      : history_[static_cast<std::size_t>(hist_idx)];
                            cursor = buf.size();
                            redraw();
                        }
                    } else if (seq == "D") { // Left arrow
                        if (cursor > 0) {
                            cursor = utf8_prev(cursor);
                            redraw();
                        }
                    } else if (seq == "C") { // Right arrow
                        if (cursor < buf.size()) {
                            cursor = utf8_next(cursor);
                            redraw();
                        }
                    } else if (seq == "H" || seq == "1~") { // Home
                        cursor = 0;
                        redraw();
                    } else if (seq == "F" || seq == "4~") { // End
                        cursor = buf.size();
                        redraw();
                    } else if (seq == "3~") { // Delete
                        if (cursor < buf.size()) {
                            const std::size_t nxt = utf8_next(cursor);
                            buf.erase(cursor, nxt - cursor);
                            redraw();
                        }
                    } else if (seq == "200~") {
                        // Bracketed paste: read raw bytes until \033[201~
                        std::string pasted;
                        const std::string end_marker = "\033[201~";
                        unsigned char pc = 0;
                        while (read_byte(pc)) {
                            pasted.push_back(static_cast<char>(pc));
                            if (pasted.size() >= end_marker.size() &&
                                pasted.compare(pasted.size() - end_marker.size(), end_marker.size(), end_marker) == 0) {
                                pasted.erase(pasted.size() - end_marker.size());
                                break;
                            }
                        }
                        // Normalize CR/CRLF to LF
                        std::string norm;
                        norm.reserve(pasted.size());
                        int lines = 1;
                        for (std::size_t i = 0; i < pasted.size(); ++i) {
                            if (pasted[i] == '\r') {
                                norm.push_back('\n');
                                ++lines;
                                if (i + 1 < pasted.size() && pasted[i + 1] == '\n') ++i;
                            } else {
                                if (pasted[i] == '\n') ++lines;
                                norm.push_back(pasted[i]);
                            }
                        }
                        if (lines > 1) {
                            move_to_bottom();
                            buf.insert(cursor, norm);
                            std::printf("\n%s  📋 Pasted %d lines (%zu B)%s\n",
                                        dim_col, lines, norm.size(), rst_col);
                            std::fflush(stdout);
                            out = std::move(buf);
                            return true;
                        }
                        buf.insert(cursor, norm);
                        cursor += norm.size();
                        redraw();
                    }
                }
                continue;
            }
            if (c < 32 && c != '\t') continue; // ignore other control bytes

            // Regular ASCII or multi-byte UTF-8 character
            std::string ch_bytes(1, static_cast<char>(c));
            int extra = 0;
            if ((c & 0xE0u) == 0xC0u) extra = 1;
            else if ((c & 0xF0u) == 0xE0u) extra = 2;
            else if ((c & 0xF8u) == 0xF0u) extra = 3;
            for (int i = 0; i < extra; ++i) {
                unsigned char cont = 0;
                if (!read_byte(cont)) break;
                ch_bytes.push_back(static_cast<char>(cont));
            }
            buf.insert(cursor, ch_bytes);
            cursor += ch_bytes.size();
            redraw();
        }
        return false;
    }

private:
    std::vector<std::string> history_;
};

} // namespace n100_tui
