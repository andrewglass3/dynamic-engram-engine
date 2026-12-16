#pragma once
// Zero-Friction Knowledge Base helpers for Dynamic User-Engram (v0.4):
//   - Path unquoting & ~ expansion (supports drag-and-drop paths in terminal)
//   - Safe .engram_delta filename stem sanitization
//   - Argument parser for `/ingest <path> [alias]`
//   - Inbox scanner (`<engram_dir>/inbox/*.{pdf,txt,md}`) & archival to `inbox/processed/`
//   - Session notes inspection, single-entry deletion, and clean rewrite (`/notes`)

#include "user_engram_delta.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace n100 {

inline std::string fnv1a_64_hex(const std::string &s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

inline std::string expand_and_unquote_path(const std::string &raw) {
    std::string s = raw;
    auto trim = [](std::string &str) {
        while (!str.empty() && (str.front() == ' ' || str.front() == '\t' || str.front() == '\r' || str.front() == '\n')) {
            str.erase(str.begin());
        }
        while (!str.empty() && (str.back() == ' ' || str.back() == '\t' || str.back() == '\r' || str.back() == '\n')) {
            str.pop_back();
        }
    };
    trim(s);
    if (s.size() >= 2 && ((s.front() == '\'' && s.back() == '\'') || (s.front() == '"' && s.back() == '"'))) {
        s = s.substr(1, s.size() - 2);
    }
    if (!s.empty() && s[0] == '~' && (s.size() == 1 || s[1] == '/')) {
        if (const char *home = std::getenv("HOME")) {
            s = std::string(home) + s.substr(1);
        }
    }
    return s;
}

inline std::string sanitize_engram_stem(const std::string &raw_stem) {
    std::string out;
    out.reserve(raw_stem.size());
    bool prev_us = false;
    for (unsigned char c : raw_stem) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::tolower(c)));
            prev_us = false;
        } else if (c == '-' || c == '_') {
            if (!out.empty() && !prev_us) {
                out.push_back(static_cast<char>(c));
                prev_us = true;
            }
        } else {
            if (!out.empty() && !prev_us) {
                out.push_back('_');
                prev_us = true;
            }
        }
    }
    while (!out.empty() && (out.back() == '_' || out.back() == '-')) out.pop_back();
    if (out.empty()) out = "document";
    return out;
}

// Parses `<path> [alias]` where `<path>` may be quoted ("my file.pdf" or 'my file.pdf')
inline bool parse_ingest_command_args(const std::string &args, std::string &out_src_path, std::string &out_alias) {
    out_src_path.clear();
    out_alias.clear();
    std::size_t i = 0;
    while (i < args.size() && (args[i] == ' ' || args[i] == '\t')) ++i;
    if (i >= args.size()) return false;

    std::string raw_path;
    if (args[i] == '"' || args[i] == '\'') {
        const char q = args[i++];
        const std::size_t start = i;
        while (i < args.size() && args[i] != q) ++i;
        raw_path = args.substr(start, i - start);
        if (i < args.size() && args[i] == q) ++i;
    } else {
        const std::size_t start = i;
        while (i < args.size() && args[i] != ' ' && args[i] != '\t') ++i;
        raw_path = args.substr(start, i - start);
    }

    while (i < args.size() && (args[i] == ' ' || args[i] == '\t')) ++i;
    if (i < args.size()) {
        std::string alias = args.substr(i);
        while (!alias.empty() && (alias.back() == ' ' || alias.back() == '\t' || alias.back() == '\r' || alias.back() == '\n')) {
            alias.pop_back();
        }
        if (!alias.empty()) out_alias = sanitize_engram_stem(alias);
    }

    out_src_path = expand_and_unquote_path(raw_path);
    return !out_src_path.empty();
}

inline bool is_supported_inbox_ext(const std::filesystem::path &p) {
    std::string ext = p.extension().string();
    for (char &c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return (ext == ".pdf" || ext == ".txt" || ext == ".md" ||
            ext == ".docx" || ext == ".odt" || ext == ".epub" || ext == ".csv");
}

// Returns sorted paths of .pdf/.txt/.md files directly inside `<engram_dir>/inbox/`
inline std::vector<std::string> scan_inbox_documents(const std::string &engram_dir) {
    std::vector<std::string> files;
    if (engram_dir.empty()) return files;
    std::error_code ec;
    const std::filesystem::path inbox_dir = std::filesystem::path(engram_dir) / "inbox";
    if (!std::filesystem::exists(inbox_dir, ec) || !std::filesystem::is_directory(inbox_dir, ec)) {
        return files;
    }
    for (const auto &entry : std::filesystem::directory_iterator(inbox_dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const auto fname = entry.path().filename().string();
        if (fname.empty() || fname[0] == '.') continue;
        if (!is_supported_inbox_ext(entry.path())) continue;
        files.push_back(entry.path().string());
    }
    std::sort(files.begin(), files.end());
    return files;
}

// Moves processed inbox source file into `<inbox_dir>/processed/` without overwriting previous archives
inline bool archive_inbox_document(const std::string &src_path, const std::string &inbox_dir,
                                   std::string *archived_path_out = nullptr, std::string *err_out = nullptr) {
    std::error_code ec;
    const std::filesystem::path proc_dir = std::filesystem::path(inbox_dir) / "processed";
    std::filesystem::create_directories(proc_dir, ec);
    if (ec) {
        if (err_out) *err_out = "Cannot create processed dir: " + ec.message();
        return false;
    }
    const std::filesystem::path src(src_path);
    std::filesystem::path dst = proc_dir / src.filename();
    int suffix = 1;
    while (std::filesystem::exists(dst, ec)) {
        dst = proc_dir / (src.stem().string() + "_" + std::to_string(suffix++) + src.extension().string());
    }
    std::filesystem::rename(src, dst, ec);
    if (ec) {
        if (err_out) *err_out = "Cannot move inbox file to processed/: " + ec.message();
        return false;
    }
    if (archived_path_out) *archived_path_out = dst.string();
    return true;
}

// Reads `sam_tokens` from a `.engram_delta` file and extracts all `[NOTATKA] ...` lines
inline std::vector<std::string> load_session_notes_from_delta(
    const std::string &delta_path,
    const std::function<std::string(int32_t)> &decode_tok) {
    std::vector<std::string> notes;
    std::ifstream f(delta_path, std::ios::binary);
    if (!f) return notes;
    UserEngramHeader hdr{};
    f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!f || hdr.magic != USER_ENGRAM_MAGIC || hdr.version != USER_ENGRAM_VERSION || hdr.n_sam_tokens == 0) {
        return notes;
    }
    std::vector<int32_t> sam_toks(static_cast<std::size_t>(hdr.n_sam_tokens));
    f.seekg(static_cast<std::streamoff>(hdr.sam_file_off), std::ios::beg);
    f.read(reinterpret_cast<char *>(sam_toks.data()), static_cast<std::streamsize>(sam_toks.size() * sizeof(int32_t)));
    if (!f) return notes;

    std::string full_text;
    for (int32_t tid : sam_toks) full_text += decode_tok(tid);

    static const std::string TAG = "[NOTATKA] ";
    std::size_t pos = 0;
    while (pos < full_text.size()) {
        std::size_t nl = full_text.find('\n', pos);
        std::string line = (nl == std::string::npos) ? full_text.substr(pos) : full_text.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind(TAG, 0) == 0) {
            std::string body = line.substr(TAG.size());
            if (!body.empty()) notes.push_back(std::move(body));
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return notes;
}

// Rewrites `session_notes.engram_delta` from a clean list of notes (removes file if list is empty)
inline bool rewrite_session_notes_delta(
    const std::string &delta_path,
    const std::vector<std::string> &notes,
    const std::function<std::vector<int32_t>(const std::string &)> &encode_fn,
    const std::function<void(const std::vector<int32_t> &, float *)> &embed_fn,
    int32_t eos_id,
    uint32_t default_buckets = 1024,
    std::string *err_out = nullptr) {
    std::error_code ec;
    if (notes.empty()) {
        std::filesystem::remove(delta_path, ec);
        return true;
    }
    const std::string tmp_path = delta_path + ".rebuild.tmp";
    std::filesystem::remove(tmp_path, ec);
    for (const std::string &note : notes) {
        const std::vector<int32_t> ntoks = encode_fn("[NOTATKA] " + note + "\n");
        alignas(32) float ctx_vec[USER_ENGRAM_D_MODEL]{};
        embed_fn(ntoks, ctx_vec);
        if (!append_live_note_to_engram_delta(tmp_path, ntoks, ctx_vec, eos_id, default_buckets, err_out)) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp_path, delta_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        if (err_out) *err_out = "Cannot finalize rewritten session_notes: " + ec.message();
        return false;
    }
    return true;
}

} // namespace n100
