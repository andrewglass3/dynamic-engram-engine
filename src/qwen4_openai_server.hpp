#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace dee_openai {

// ----------------------------------------------------------------------------
// JSON helpers (zero-dependency minimal parser + serializer)
// ----------------------------------------------------------------------------
inline std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    bool is_null() const noexcept { return type == Type::Null; }
    bool is_bool() const noexcept { return type == Type::Bool; }
    bool is_number() const noexcept { return type == Type::Number; }
    bool is_string() const noexcept { return type == Type::String; }
    bool is_array() const noexcept { return type == Type::Array; }
    bool is_object() const noexcept { return type == Type::Object; }

    const JsonValue *get(const std::string &key) const noexcept {
        if (type != Type::Object) return nullptr;
        auto it = obj_val.find(key);
        return (it != obj_val.end()) ? &it->second : nullptr;
    }

    std::string get_string(const std::string &key, const std::string &def = "") const {
        const JsonValue *v = get(key);
        return (v && v->is_string()) ? v->str_val : def;
    }

    bool get_bool(const std::string &key, bool def = false) const noexcept {
        const JsonValue *v = get(key);
        return (v && v->is_bool()) ? v->bool_val : def;
    }

    double get_number(const std::string &key, double def = 0.0) const noexcept {
        const JsonValue *v = get(key);
        return (v && v->is_number()) ? v->num_val : def;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string src) : s_(std::move(src)) {}

    bool parse(JsonValue &out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    std::string s_;
    std::size_t pos_ = 0;

    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t &val) noexcept {
        if (pos_ + 4 > s_.size()) return false;
        val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(10 + (c - 'A'));
            else return false;
        }
        return true;
    }

    bool parse_string(std::string &out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low)) return false;
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(double &out) {
        const char *start = s_.c_str() + pos_;
        char *end = nullptr;
        out = std::strtod(start, &end);
        if (end == start) return false;
        pos_ = static_cast<std::size_t>(end - s_.c_str());
        return true;
    }

    bool parse_array(JsonValue &out) {
        if (pos_ >= s_.size() || s_[pos_] != '[') return false;
        ++pos_;
        out.type = JsonValue::Type::Array;
        out.arr_val.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            JsonValue elem;
            skip_ws();
            if (!parse_value(elem)) return false;
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return false;
        }
        return false;
    }

    bool parse_object(JsonValue &out) {
        if (pos_ >= s_.size() || s_[pos_] != '{') return false;
        ++pos_;
        out.type = JsonValue::Type::Object;
        out.obj_val.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            skip_ws();
            JsonValue val;
            if (!parse_value(val)) return false;
            out.obj_val[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return false;
        }
        return false;
    }

    bool parse_value(JsonValue &out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '{') return parse_object(out);
        if (c == '[') return parse_array(out);
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.str_val);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            out.type = JsonValue::Type::Bool;
            out.bool_val = true;
            pos_ += 4;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            out.type = JsonValue::Type::Bool;
            out.bool_val = false;
            pos_ += 5;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            out.type = JsonValue::Type::Null;
            pos_ += 4;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            out.type = JsonValue::Type::Number;
            return parse_number(out.num_val);
        }
        return false;
    }
};

// ----------------------------------------------------------------------------
// Stop-sequence streaming filter (prevents leaking partial stop strings)
// ----------------------------------------------------------------------------
class StopSequenceFilter {
public:
    explicit StopSequenceFilter(std::vector<std::string> stops) {
        for (auto &st : stops) {
            if (!st.empty()) {
                max_len_ = std::max(max_len_, st.size());
                stops_.push_back(std::move(st));
            }
        }
    }

    bool stopped() const noexcept { return stopped_; }

    // Appends piece, returns safe text ready to emit to client.
    std::string push(const std::string &piece) {
        if (stopped_ || piece.empty()) return {};
        if (stops_.empty()) return piece;

        buf_ += piece;
        std::size_t earliest = std::string::npos;
        for (const auto &st : stops_) {
            const std::size_t idx = buf_.find(st);
            if (idx != std::string::npos && idx < earliest) {
                earliest = idx;
            }
        }
        if (earliest != std::string::npos) {
            stopped_ = true;
            std::string emit = buf_.substr(0, earliest);
            buf_.clear();
            return emit;
        }

        const std::size_t keep = (max_len_ > 1) ? (max_len_ - 1) : 0;
        if (buf_.size() > keep) {
            const std::size_t flush_n = buf_.size() - keep;
            std::string emit = buf_.substr(0, flush_n);
            buf_.erase(0, flush_n);
            return emit;
        }
        return {};
    }

    std::string flush() {
        if (stopped_) {
            buf_.clear();
            return {};
        }
        std::string emit = std::move(buf_);
        buf_.clear();
        return emit;
    }

private:
    std::vector<std::string> stops_;
    std::size_t max_len_ = 0;
    std::string buf_;
    bool stopped_ = false;
};

// ----------------------------------------------------------------------------
// Prompt formatting helpers (ChatML + FIM)
// ----------------------------------------------------------------------------
inline std::string extract_message_content(const JsonValue &msg) {
    const JsonValue *c = msg.get("content");
    if (!c) return "";
    if (c->is_string()) return c->str_val;
    if (c->is_array()) {
        std::string combined;
        for (const auto &part : c->arr_val) {
            if (part.is_string()) {
                combined += part.str_val;
            } else if (part.is_object()) {
                const std::string t = part.get_string("text");
                if (!t.empty()) combined += t;
            }
        }
        return combined;
    }
    return "";
}

inline std::string format_chatml_messages(const std::vector<JsonValue> &messages,
                                          bool no_think) {
    std::string prompt;
    for (const auto &msg : messages) {
        if (!msg.is_object()) continue;
        std::string role = msg.get_string("role", "user");
        if (role == "developer") role = "system";
        const std::string content = extract_message_content(msg);
        prompt += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
    }
    prompt += "<|im_start|>assistant\n";
    prompt += no_think ? "<think>\n\n</think>\n\n" : "<think>";
    return prompt;
}

inline std::vector<std::string> extract_stop_sequences(const JsonValue &body) {
    std::vector<std::string> stops;
    const JsonValue *sv = body.get("stop");
    if (!sv) return stops;
    if (sv->is_string() && !sv->str_val.empty()) {
        stops.push_back(sv->str_val);
    } else if (sv->is_array()) {
        for (const auto &el : sv->arr_val) {
            if (el.is_string() && !el.str_val.empty()) {
                stops.push_back(el.str_val);
            }
        }
    }
    return stops;
}

// ----------------------------------------------------------------------------
// OpenAI Generation Contract
// ----------------------------------------------------------------------------
struct OpenAiGenRequest {
    std::string formatted_prompt;
    int max_tokens = 1024;
    float temperature = 0.2f;
    float top_p = 0.95f;
    float repeat_penalty = 1.05f;
    float presence_penalty = 0.0f;
    bool is_completion = false;
    bool strip_think_tags = true;
};

struct OpenAiGenResult {
    int prompt_tokens = 0;
    int completion_tokens = 0;
    std::string finish_reason = "stop"; // "stop" | "length"
    double prefill_ms = 0.0;
    double tok_s = 0.0;
};

using OpenAiGenerateFn = std::function<OpenAiGenResult(
    const OpenAiGenRequest &req,
    const std::function<bool(const std::string &piece)> &on_piece)>;

struct OpenAiServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "qwen4-35b-a3b";
    int max_seq = 16384;
    int default_max_tokens = 2048;
    float default_temp = 0.2f;
    float default_repeat_penalty = 1.05f;
    float default_presence_penalty = 0.0f;
    bool no_think = true;
    bool has_fim_tokens = false;
};

// ----------------------------------------------------------------------------
// POSIX HTTP/1.1 Server
// ----------------------------------------------------------------------------
class OpenAiHttpServer {
public:
    OpenAiHttpServer(OpenAiServerConfig cfg, OpenAiGenerateFn gen_fn)
        : cfg_(std::move(cfg)), gen_fn_(std::move(gen_fn)) {}

    bool run(volatile sig_atomic_t *stop_flag = nullptr) {
        std::signal(SIGPIPE, SIG_IGN);

        int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv_fd < 0) {
            std::fprintf(stderr, "[OPENAI-SERVER] socket() failed: %s\n", std::strerror(errno));
            return false;
        }
        int opt = 1;
        ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
        if (cfg_.host == "0.0.0.0" || cfg_.host.empty()) {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
            std::fprintf(stderr, "[OPENAI-SERVER] Invalid bind host: %s\n", cfg_.host.c_str());
            ::close(srv_fd);
            return false;
        }

        if (::bind(srv_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
            std::fprintf(stderr, "[OPENAI-SERVER] bind(%s:%d) failed: %s\n",
                         cfg_.host.c_str(), cfg_.port, std::strerror(errno));
            ::close(srv_fd);
            return false;
        }
        if (::listen(srv_fd, 16) < 0) {
            std::fprintf(stderr, "[OPENAI-SERVER] listen() failed: %s\n", std::strerror(errno));
            ::close(srv_fd);
            return false;
        }

        std::fprintf(stderr,
            "\n========================================================================\n"
            "  dynamic-engram-engine OpenAI-Compatible API Server\n"
            "========================================================================\n"
            "  Base URL  : http://%s:%d/v1\n"
            "  Model ID  : %s (max_seq=%d, no_think=%s, fim=%s)\n"
            "  Endpoints : GET  /health\n"
            "              GET  /v1/models\n"
            "              POST /v1/chat/completions  (chat / code edits, SSE stream)\n"
            "              POST /v1/completions       (autocomplete / FIM, SSE stream)\n"
            "  Press Ctrl+C to stop.\n"
            "========================================================================\n\n",
            cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str(), cfg_.max_seq,
            cfg_.no_think ? "ON" : "OFF", cfg_.has_fim_tokens ? "YES" : "NO");
        std::fflush(stderr);

        while (!(stop_flag && *stop_flag)) {
            pollfd pfd{};
            pfd.fd = srv_fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 250);
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (pr == 0) continue;

            sockaddr_in cli_addr{};
            socklen_t cli_len = sizeof(cli_addr);
            int cli_fd = ::accept(srv_fd, reinterpret_cast<sockaddr *>(&cli_addr), &cli_len);
            if (cli_fd < 0) {
                if (errno == EINTR) continue;
                continue;
            }
#ifdef SO_NOSIGPIPE
            int no_sigpipe = 1;
            ::setsockopt(cli_fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, sizeof(no_sigpipe));
#endif
            handle_client(cli_fd);
            ::close(cli_fd);
        }

        ::close(srv_fd);
        std::fprintf(stderr, "[OPENAI-SERVER] Shutting down cleanly.\n");
        return true;
    }

private:
    OpenAiServerConfig cfg_;
    OpenAiGenerateFn gen_fn_;
    std::atomic<uint64_t> req_counter_{0};

    struct HttpRequest {
        std::string method;
        std::string path;
        std::map<std::string, std::string> headers;
        std::string body;
    };

    static std::string to_lower(std::string s) {
        for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }

    static bool send_all(int fd, const char *data, std::size_t len) noexcept {
        std::size_t off = 0;
        while (off < len) {
#ifdef MSG_NOSIGNAL
            const ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
#else
            const ssize_t n = ::send(fd, data + off, len - off, 0);
#endif
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            off += static_cast<std::size_t>(n);
        }
        return true;
    }

    static bool send_str(int fd, const std::string &s) noexcept {
        return send_all(fd, s.data(), s.size());
    }

    static void send_json(int fd, int status, const char *status_text, const std::string &body) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
            << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        send_str(fd, oss.str());
    }

    static void send_error(int fd, int status, const char *status_text, const std::string &msg) {
        const std::string body =
            "{\"error\":{\"message\":\"" + json_escape(msg) +
            "\",\"type\":\"invalid_request_error\"}}";
        send_json(fd, status, status_text, body);
    }

    static bool send_sse_headers(int fd) {
        static const std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Connection: close\r\n\r\n";
        return send_str(fd, hdr);
    }

    static bool decode_chunked_body(const std::string &raw, std::string &out) {
        out.clear();
        std::size_t pos = 0;
        while (pos < raw.size()) {
            const std::size_t crlf = raw.find("\r\n", pos);
            if (crlf == std::string::npos) return false;
            std::string hex_sz = raw.substr(pos, crlf - pos);
            const std::size_t semi = hex_sz.find(';');
            if (semi != std::string::npos) hex_sz.resize(semi);
            const std::size_t chunk_len = std::strtoull(hex_sz.c_str(), nullptr, 16);
            pos = crlf + 2;
            if (chunk_len == 0) return true;
            if (pos + chunk_len + 2 > raw.size()) return false;
            out.append(raw, pos, chunk_len);
            pos += chunk_len + 2;
        }
        return false;
    }

    static bool read_http_request(int fd, HttpRequest &req) {
        constexpr std::size_t MAX_BODY_BYTES = 16 * 1024 * 1024;
        std::string raw;
        raw.reserve(4096);
        char buf[8192];
        std::size_t hdr_end = std::string::npos;

        while (hdr_end == std::string::npos) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            raw.append(buf, static_cast<std::size_t>(n));
            hdr_end = raw.find("\r\n\r\n");
            if (raw.size() > 65536 && hdr_end == std::string::npos) return false;
        }

        const std::string hdr_block = raw.substr(0, hdr_end);
        const std::size_t line_end = hdr_block.find("\r\n");
        const std::string req_line = hdr_block.substr(0, line_end);
        {
            std::istringstream iss(req_line);
            std::string proto;
            if (!(iss >> req.method >> req.path >> proto)) return false;
            const std::size_t q = req.path.find('?');
            if (q != std::string::npos) req.path.resize(q);
        }

        if (line_end != std::string::npos) {
            std::size_t p = line_end + 2;
            while (p < hdr_block.size()) {
                std::size_t next = hdr_block.find("\r\n", p);
                if (next == std::string::npos) next = hdr_block.size();
                const std::string line = hdr_block.substr(p, next - p);
                const std::size_t col = line.find(':');
                if (col != std::string::npos) {
                    std::string k = to_lower(line.substr(0, col));
                    std::size_t vs = col + 1;
                    while (vs < line.size() && (line[vs] == ' ' || line[vs] == '\t')) ++vs;
                    req.headers[k] = line.substr(vs);
                }
                p = next + 2;
            }
        }

        std::string body_buf = raw.substr(hdr_end + 4);
        const auto te_it = req.headers.find("transfer-encoding");
        const bool is_chunked = (te_it != req.headers.end() &&
                                 to_lower(te_it->second).find("chunked") != std::string::npos);

        if (is_chunked) {
            std::string decoded;
            while (!decode_chunked_body(body_buf, decoded)) {
                if (body_buf.size() > MAX_BODY_BYTES) return false;
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) return false;
                body_buf.append(buf, static_cast<std::size_t>(n));
            }
            req.body = std::move(decoded);
            return true;
        }

        std::size_t content_len = 0;
        const auto cl_it = req.headers.find("content-length");
        if (cl_it != req.headers.end()) {
            content_len = std::strtoull(cl_it->second.c_str(), nullptr, 10);
            if (content_len > MAX_BODY_BYTES) return false;
        }
        while (body_buf.size() < content_len) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            body_buf.append(buf, static_cast<std::size_t>(n));
        }
        if (content_len > 0 && body_buf.size() > content_len) {
            body_buf.resize(content_len);
        }
        req.body = std::move(body_buf);
        return true;
    }

    void handle_client(int fd) {
        HttpRequest req;
        if (!read_http_request(fd, req)) return;

        if (req.method == "OPTIONS") {
            static const std::string resp =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Content-Length: 0\r\n"
                "Connection: close\r\n\r\n";
            send_str(fd, resp);
            return;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
            const std::string body =
                "{\"status\":\"ok\",\"model\":\"" + json_escape(cfg_.model_id) +
                "\",\"max_seq\":" + std::to_string(cfg_.max_seq) + "}";
            send_json(fd, 200, "OK", body);
            return;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            const long long now = static_cast<long long>(std::time(nullptr));
            const std::string body =
                "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg_.model_id) +
                "\",\"object\":\"model\",\"created\":" + std::to_string(now) +
                ",\"owned_by\":\"dynamic-engram-engine\"}]}";
            send_json(fd, 200, "OK", body);
            return;
        }

        if (req.method == "POST" &&
            (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
            handle_chat_completions(fd, req.body);
            return;
        }

        if (req.method == "POST" &&
            (req.path == "/v1/completions" || req.path == "/completions")) {
            handle_text_completions(fd, req.body);
            return;
        }

        send_error(fd, 404, "Not Found", "Unknown endpoint: " + req.path);
    }

    void handle_chat_completions(int fd, const std::string &raw_body) {
        JsonValue body;
        JsonParser parser(raw_body);
        if (!parser.parse(body) || !body.is_object()) {
            send_error(fd, 400, "Bad Request", "Invalid JSON body");
            return;
        }

        const JsonValue *msgs = body.get("messages");
        if (!msgs || !msgs->is_array() || msgs->arr_val.empty()) {
            send_error(fd, 400, "Bad Request", "Missing non-empty 'messages' array");
            return;
        }

        OpenAiGenRequest greq;
        greq.formatted_prompt = format_chatml_messages(msgs->arr_val, cfg_.no_think);
        greq.is_completion = false;
        greq.strip_think_tags = cfg_.no_think;

        int max_toks = cfg_.default_max_tokens;
        if (body.get("max_completion_tokens") && body.get("max_completion_tokens")->is_number()) {
            max_toks = static_cast<int>(body.get_number("max_completion_tokens", max_toks));
        } else if (body.get("max_tokens") && body.get("max_tokens")->is_number()) {
            max_toks = static_cast<int>(body.get_number("max_tokens", max_toks));
        }
        greq.max_tokens = std::clamp(max_toks, 1, std::max(1, cfg_.max_seq - 16));
        greq.temperature = static_cast<float>(std::clamp(body.get_number("temperature", cfg_.default_temp), 0.0, 2.0));
        greq.top_p = static_cast<float>(std::clamp(body.get_number("top_p", 0.95), 0.01, 1.0));
        greq.repeat_penalty = static_cast<float>(std::clamp(body.get_number("repeat_penalty", cfg_.default_repeat_penalty), 1.0, 2.0));
        greq.presence_penalty = static_cast<float>(std::clamp(body.get_number("presence_penalty", cfg_.default_presence_penalty), 0.0, 2.0));

        const bool stream = body.get_bool("stream", false);
        const std::string model_out = body.get_string("model", cfg_.model_id);
        const std::string cid = "chatcmpl-" + std::to_string(++req_counter_);
        const long long created = static_cast<long long>(std::time(nullptr));
        StopSequenceFilter stop_filter(extract_stop_sequences(body));

        std::fprintf(stderr, "[OPENAI] POST /v1/chat/completions stream=%d max_tokens=%d temp=%.2f\n",
                     stream ? 1 : 0, greq.max_tokens, greq.temperature);

        if (stream) {
            if (!send_sse_headers(fd)) return;
            const std::string role_chunk =
                "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
            if (!send_str(fd, role_chunk)) return;

            bool client_ok = true;
            auto res = gen_fn_(greq, [&](const std::string &piece) -> bool {
                const std::string safe = stop_filter.push(piece);
                if (!safe.empty()) {
                    const std::string chunk =
                        "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(safe) +
                        "\"},\"finish_reason\":null}]}\n\n";
                    if (!send_str(fd, chunk)) {
                        client_ok = false;
                        return false;
                    }
                }
                return !stop_filter.stopped();
            });

            if (client_ok) {
                const std::string tail = stop_filter.flush();
                if (!tail.empty()) {
                    const std::string chunk =
                        "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(tail) +
                        "\"},\"finish_reason\":null}]}\n\n";
                    client_ok = send_str(fd, chunk);
                }
            }
            if (client_ok) {
                const std::string fin = stop_filter.stopped() ? "stop" : res.finish_reason;
                const std::string done_chunk =
                    "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fin +
                    "\"}]}\n\ndata: [DONE]\n\n";
                send_str(fd, done_chunk);
            }
            std::fprintf(stderr, "[OPENAI] done id=%s prompt=%d gen=%d prefill=%.0fms speed=%.2f tok/s%s\n",
                         cid.c_str(), res.prompt_tokens, res.completion_tokens, res.prefill_ms, res.tok_s,
                         client_ok ? "" : " (client disconnected)");
            return;
        }

        std::string full_text;
        auto res = gen_fn_(greq, [&](const std::string &piece) -> bool {
            full_text += stop_filter.push(piece);
            return !stop_filter.stopped();
        });
        full_text += stop_filter.flush();
        const std::string fin = stop_filter.stopped() ? "stop" : res.finish_reason;

        const std::string resp =
            "{\"id\":\"" + cid + "\",\"object\":\"chat.completion\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
            "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
            json_escape(full_text) + "\"},\"finish_reason\":\"" + fin +
            "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(res.prompt_tokens) +
            ",\"completion_tokens\":" + std::to_string(res.completion_tokens) +
            ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.completion_tokens) + "}}";
        send_json(fd, 200, "OK", resp);
        std::fprintf(stderr, "[OPENAI] done id=%s prompt=%d gen=%d prefill=%.0fms speed=%.2f tok/s\n",
                     cid.c_str(), res.prompt_tokens, res.completion_tokens, res.prefill_ms, res.tok_s);
    }

    void handle_text_completions(int fd, const std::string &raw_body) {
        JsonValue body;
        JsonParser parser(raw_body);
        if (!parser.parse(body) || !body.is_object()) {
            send_error(fd, 400, "Bad Request", "Invalid JSON body");
            return;
        }

        std::string prompt_str;
        const JsonValue *pv = body.get("prompt");
        if (pv && pv->is_string()) {
            prompt_str = pv->str_val;
        } else if (pv && pv->is_array() && !pv->arr_val.empty() && pv->arr_val[0].is_string()) {
            prompt_str = pv->arr_val[0].str_val;
        } else {
            send_error(fd, 400, "Bad Request", "Missing 'prompt' string");
            return;
        }

        const std::string suffix = body.get_string("suffix", "");
        OpenAiGenRequest greq;
        if (!suffix.empty() && cfg_.has_fim_tokens) {
            greq.formatted_prompt = "<|fim_prefix|>" + prompt_str + "<|fim_suffix|>" + suffix + "<|fim_middle|>";
        } else {
            greq.formatted_prompt = prompt_str;
        }
        greq.is_completion = true;
        greq.strip_think_tags = false;

        const int max_toks = static_cast<int>(body.get_number("max_tokens", 128));
        greq.max_tokens = std::clamp(max_toks, 1, std::max(1, cfg_.max_seq - 16));
        greq.temperature = static_cast<float>(std::clamp(body.get_number("temperature", 0.0), 0.0, 2.0));
        greq.top_p = static_cast<float>(std::clamp(body.get_number("top_p", 0.95), 0.01, 1.0));
        greq.repeat_penalty = static_cast<float>(std::clamp(body.get_number("repeat_penalty", 1.0), 1.0, 2.0));
        greq.presence_penalty = static_cast<float>(std::clamp(body.get_number("presence_penalty", 0.0), 0.0, 2.0));

        const bool stream = body.get_bool("stream", false);
        const std::string model_out = body.get_string("model", cfg_.model_id);
        const std::string cid = "cmpl-" + std::to_string(++req_counter_);
        const long long created = static_cast<long long>(std::time(nullptr));
        StopSequenceFilter stop_filter(extract_stop_sequences(body));

        std::fprintf(stderr, "[OPENAI] POST /v1/completions stream=%d max_tokens=%d temp=%.2f\n",
                     stream ? 1 : 0, greq.max_tokens, greq.temperature);

        if (stream) {
            if (!send_sse_headers(fd)) return;
            bool client_ok = true;
            auto res = gen_fn_(greq, [&](const std::string &piece) -> bool {
                const std::string safe = stop_filter.push(piece);
                if (!safe.empty()) {
                    const std::string chunk =
                        "data: {\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                        "\",\"choices\":[{\"text\":\"" + json_escape(safe) +
                        "\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                    if (!send_str(fd, chunk)) {
                        client_ok = false;
                        return false;
                    }
                }
                return !stop_filter.stopped();
            });

            if (client_ok) {
                const std::string tail = stop_filter.flush();
                if (!tail.empty()) {
                    const std::string chunk =
                        "data: {\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                        "\",\"choices\":[{\"text\":\"" + json_escape(tail) +
                        "\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                    client_ok = send_str(fd, chunk);
                }
            }
            if (client_ok) {
                const std::string fin = stop_filter.stopped() ? "stop" : res.finish_reason;
                const std::string done_chunk =
                    "data: {\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
                    "\",\"choices\":[{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"" +
                    fin + "\"}]}\n\ndata: [DONE]\n\n";
                send_str(fd, done_chunk);
            }
            std::fprintf(stderr, "[OPENAI] done id=%s prompt=%d gen=%d prefill=%.0fms speed=%.2f tok/s%s\n",
                         cid.c_str(), res.prompt_tokens, res.completion_tokens, res.prefill_ms, res.tok_s,
                         client_ok ? "" : " (client disconnected)");
            return;
        }

        std::string full_text;
        auto res = gen_fn_(greq, [&](const std::string &piece) -> bool {
            full_text += stop_filter.push(piece);
            return !stop_filter.stopped();
        });
        full_text += stop_filter.flush();
        const std::string fin = stop_filter.stopped() ? "stop" : res.finish_reason;

        const std::string resp =
            "{\"id\":\"" + cid + "\",\"object\":\"text_completion\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(model_out) +
            "\",\"choices\":[{\"text\":\"" + json_escape(full_text) +
            "\",\"index\":0,\"logprobs\":null,\"finish_reason\":\"" + fin +
            "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(res.prompt_tokens) +
            ",\"completion_tokens\":" + std::to_string(res.completion_tokens) +
            ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.completion_tokens) + "}}";
        send_json(fd, 200, "OK", resp);
        std::fprintf(stderr, "[OPENAI] done id=%s prompt=%d gen=%d prefill=%.0fms speed=%.2f tok/s\n",
                     cid.c_str(), res.prompt_tokens, res.completion_tokens, res.prefill_ms, res.tok_s);
    }
};

} // namespace dee_openai
