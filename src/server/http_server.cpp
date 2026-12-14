#include "server/http_server.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <utility>

namespace promethevs::server {
namespace {

constexpr std::size_t kMaxHeaderBytes = 64 * 1024;
constexpr std::size_t kMaxBodyBytes = 32 * 1024 * 1024;

bool send_all(int fd, const char* data, std::size_t len) {
    std::size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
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
                break;
        }
    }
    return out;
}

std::string timings_to_json(const CompletionTimings& t) {
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "{\"prompt_n\":%d,\"predicted_n\":%d,\"predicted_per_second\":%.4f,"
        "\"prefill_s\":%.6f,\"decode_s\":%.6f,\"overturns\":%lld}",
        t.prompt_n, t.predicted_n, t.predicted_per_second,
        t.prefill_s, t.decode_s, t.overturns);
    return std::string(buf);
}

// Minimal, dependency-free JSON object scanner for flat/simple request payloads.
class JsonScanner {
public:
    explicit JsonScanner(const std::string& src) : s_(src), pos_(0) {}

    bool parse_object(const std::function<void(const std::string& key)>& on_key) {
        skip_ws();
        if (!consume('{')) return false;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (!consume(':')) return false;
            skip_ws();
            on_key(key);
            skip_ws();
            if (consume(',')) continue;
            if (consume('}')) return true;
            return false;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (!consume('"')) return false;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return false;
                        unsigned int cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
                            else return false;
                        }
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out = true;
            return true;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool parse_double(double& out) {
        skip_ws();
        const char* start = s_.c_str() + pos_;
        char* end = nullptr;
        double val = std::strtod(start, &end);
        if (end == start) return false;
        pos_ += static_cast<std::size_t>(end - start);
        out = val;
        return true;
    }

    bool parse_int(int& out) {
        double v = 0.0;
        if (!parse_double(v)) return false;
        out = static_cast<int>(v);
        return true;
    }

    bool parse_int32_array(std::vector<int32_t>& out) {
        skip_ws();
        if (!consume('[')) return false;
        out.clear();
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < s_.size()) {
            int val = 0;
            if (!parse_int(val)) return false;
            out.push_back(static_cast<int32_t>(val));
            skip_ws();
            if (consume(',')) continue;
            if (consume(']')) return true;
            return false;
        }
        return false;
    }

    void skip_value() {
        skip_ws();
        if (pos_ >= s_.size()) return;
        char c = peek();
        if (c == '"') {
            std::string dummy;
            parse_string(dummy);
        } else if (c == '{') {
            int depth = 0;
            while (pos_ < s_.size()) {
                char ch = s_[pos_++];
                if (ch == '"') {
                    --pos_;
                    std::string dummy;
                    parse_string(dummy);
                } else if (ch == '{') {
                    ++depth;
                } else if (ch == '}') {
                    if (--depth == 0) break;
                }
            }
        } else if (c == '[') {
            int depth = 0;
            while (pos_ < s_.size()) {
                char ch = s_[pos_++];
                if (ch == '"') {
                    --pos_;
                    std::string dummy;
                    parse_string(dummy);
                } else if (ch == '[') {
                    ++depth;
                } else if (ch == ']') {
                    if (--depth == 0) break;
                }
            }
        } else {
            while (pos_ < s_.size()) {
                char ch = s_[pos_];
                if (ch == ',' || ch == '}' || ch == ']' || std::isspace(static_cast<unsigned char>(ch))) {
                    break;
                }
                ++pos_;
            }
        }
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }
    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
    bool consume(char expected) {
        if (pos_ < s_.size() && s_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    const std::string& s_;
    std::size_t pos_;
};

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

void send_json_response(int fd, int status_code, const char* status_text, const std::string& body) {
    char header[256];
    int n = std::snprintf(
        header, sizeof(header),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n\r\n",
        status_code, status_text, body.size());
    if (n > 0) {
        send_all(fd, header, static_cast<std::size_t>(n));
        send_str(fd, body);
    }
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    raw.reserve(4096);
    std::size_t header_end = std::string::npos;

    char buf[4096];
    while (header_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        raw.append(buf, static_cast<std::size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > kMaxHeaderBytes && header_end == std::string::npos) {
            return false;
        }
    }

    std::size_t line_end = raw.find("\r\n");
    if (line_end == std::string::npos) return false;
    std::string req_line = raw.substr(0, line_end);

    std::size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    std::size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;

    method = req_line.substr(0, sp1);
    path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    std::size_t qpos = path.find('?');
    if (qpos != std::string::npos) {
        path.resize(qpos);
    }

    std::size_t content_length = 0;
    std::size_t pos = line_end + 2;
    while (pos < header_end) {
        std::size_t next = raw.find("\r\n", pos);
        if (next == std::string::npos || next > header_end) next = header_end;
        std::string hline = raw.substr(pos, next - pos);
        std::size_t colon = hline.find(':');
        if (colon != std::string::npos) {
            std::string hname = to_lower_ascii(hline.substr(0, colon));
            if (hname == "content-length") {
                std::string val = hline.substr(colon + 1);
                content_length = static_cast<std::size_t>(std::strtoull(val.c_str(), nullptr, 10));
            }
        }
        pos = next + 2;
    }

    if (content_length > kMaxBodyBytes) return false;

    std::size_t body_start = header_end + 4;
    body = raw.substr(body_start);
    while (body.size() < content_length) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        body.append(buf, static_cast<std::size_t>(n));
    }
    if (body.size() > content_length) {
        body.resize(content_length);
    }
    return true;
}

}  // namespace

HttpServer::HttpServer(uint16_t port, EngineCallbacks callbacks)
    : requested_port_(port), callbacks_(std::move(callbacks)) {}

HttpServer::~HttpServer() {
    stop();
}

bool HttpServer::start() {
    if (running_.load()) return true;

    if (::pipe(wake_pipe_) != 0) {
        return false;
    }

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        ::close(wake_pipe_[0]);
        ::close(wake_pipe_[1]);
        wake_pipe_[0] = wake_pipe_[1] = -1;
        return false;
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(requested_port_);

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(listen_fd_);
        ::close(wake_pipe_[0]);
        ::close(wake_pipe_[1]);
        listen_fd_ = wake_pipe_[0] = wake_pipe_[1] = -1;
        return false;
    }

    sockaddr_in actual{};
    socklen_t actual_len = sizeof(actual);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&actual), &actual_len) == 0) {
        bound_port_.store(ntohs(actual.sin_port));
    } else {
        bound_port_.store(requested_port_);
    }

    if (::listen(listen_fd_, 64) != 0) {
        ::close(listen_fd_);
        ::close(wake_pipe_[0]);
        ::close(wake_pipe_[1]);
        listen_fd_ = wake_pipe_[0] = wake_pipe_[1] = -1;
        return false;
    }

    stop_requested_.store(false);
    running_.store(true);
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    return true;
}

void HttpServer::stop() {
    if (!running_.exchange(false)) return;
    stop_requested_.store(true);

    if (wake_pipe_[1] >= 0) {
        char b = 1;
        ssize_t ignored = ::write(wake_pipe_[1], &b, 1);
        (void)ignored;
    }

    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }

    {
        std::lock_guard<std::mutex> lk(workers_mu_);
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (wake_pipe_[0] >= 0) {
        ::close(wake_pipe_[0]);
        wake_pipe_[0] = -1;
    }
    if (wake_pipe_[1] >= 0) {
        ::close(wake_pipe_[1]);
        wake_pipe_[1] = -1;
    }
}

void HttpServer::accept_loop() {
    while (!stop_requested_.load()) {
        pollfd fds[2]{};
        fds[0].fd = listen_fd_;
        fds[0].events = POLLIN;
        fds[1].fd = wake_pipe_[0];
        fds[1].events = POLLIN;

        int rc = ::poll(fds, 2, 200);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (fds[1].revents & POLLIN) {
            break;
        }
        if (fds[0].revents & POLLIN) {
            sockaddr_in peer{};
            socklen_t peer_len = sizeof(peer);
            int client_fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &peer_len);
            if (client_fd < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                break;
            }
            int nodelay = 1;
            ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

            std::lock_guard<std::mutex> lk(workers_mu_);
            workers_.emplace_back(&HttpServer::handle_client, this, client_fd);
        }
    }
}

void HttpServer::handle_client(int client_fd) {
    std::string method;
    std::string path;
    std::string body;

    if (!read_http_request(client_fd, method, path, body)) {
        ::close(client_fd);
        return;
    }

    if (method == "OPTIONS") {
        const char* preflight =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        send_all(client_fd, preflight, std::strlen(preflight));
        ::close(client_fd);
        return;
    }

    if (method == "GET" && path == "/health") {
        std::string resp = callbacks_.health_fn ? callbacks_.health_fn() : "{\"status\":\"ok\"}";
        send_json_response(client_fd, 200, "OK", resp);
    } else if (method == "POST" && path == "/completion") {
        CompletionRequest req;
        JsonScanner scanner(body);
        scanner.parse_object([&](const std::string& key) {
            if (key == "prompt") {
                scanner.parse_string(req.prompt);
            } else if (key == "prompt_ids") {
                scanner.parse_int32_array(req.prompt_ids);
            } else if (key == "n_predict") {
                scanner.parse_int(req.n_predict);
            } else if (key == "stream") {
                scanner.parse_bool(req.stream);
            } else if (key == "scf_margin") {
                double d = -1.0;
                if (scanner.parse_double(d)) {
                    req.scf_margin = static_cast<float>(d);
                }
            } else {
                scanner.skip_value();
            }
        });

        if (!callbacks_.complete_fn) {
            send_json_response(client_fd, 503, "Service Unavailable",
                               "{\"error\":\"complete_fn not configured\"}");
            ::close(client_fd);
            return;
        }

        CompletionTimings timings;
        std::string full_text;

        if (req.stream) {
            const char* sse_headers =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n"
                "Access-Control-Allow-Origin: *\r\n\r\n";
            if (!send_all(client_fd, sse_headers, std::strlen(sse_headers))) {
                ::close(client_fd);
                return;
            }

            bool ok = callbacks_.complete_fn(
                req,
                [&](const std::string& piece) -> bool {
                    std::string chunk = "data: {\"content\":\"" + json_escape(piece) +
                                        "\",\"stop\":false}\n\n";
                    return send_str(client_fd, chunk);
                },
                timings, full_text);

            if (ok) {
                std::string final_evt = "data: {\"content\":\"\",\"stop\":true,\"timings\":" +
                                        timings_to_json(timings) + "}\n\n";
                send_str(client_fd, final_evt);
            } else {
                std::string err_msg = full_text.empty() ? "completion failed" : full_text;
                std::string err_evt = "data: {\"error\":\"" + json_escape(err_msg) +
                                      "\",\"stop\":true}\n\n";
                send_str(client_fd, err_evt);
            }
        } else {
            bool ok = callbacks_.complete_fn(req, {}, timings, full_text);
            if (ok) {
                std::string resp = "{\"content\":\"" + json_escape(full_text) +
                                   "\",\"timings\":" + timings_to_json(timings) + "}";
                send_json_response(client_fd, 200, "OK", resp);
            } else {
                std::string err_msg = full_text.empty() ? "completion failed" : full_text;
                send_json_response(client_fd, 500, "Internal Server Error",
                                   "{\"error\":\"" + json_escape(err_msg) + "\"}");
            }
        }
    } else if (method == "POST" && path == "/state/save") {
        std::string name;
        JsonScanner scanner(body);
        scanner.parse_object([&](const std::string& key) {
            if (key == "name") scanner.parse_string(name);
            else scanner.skip_value();
        });
        std::string resp = callbacks_.state_save_fn ? callbacks_.state_save_fn(name)
                                                    : "{\"ok\":false,\"error\":\"unsupported\"}";
        send_json_response(client_fd, 200, "OK", resp);
    } else if (method == "POST" && path == "/state/load") {
        std::string name;
        JsonScanner scanner(body);
        scanner.parse_object([&](const std::string& key) {
            if (key == "name") scanner.parse_string(name);
            else scanner.skip_value();
        });
        std::string resp = callbacks_.state_load_fn ? callbacks_.state_load_fn(name)
                                                    : "{\"ok\":false,\"error\":\"unsupported\"}";
        send_json_response(client_fd, 200, "OK", resp);
    } else if (method == "GET" && path == "/state/list") {
        std::string resp = callbacks_.state_list_fn ? callbacks_.state_list_fn()
                                                    : "{\"states\":[]}";
        send_json_response(client_fd, 200, "OK", resp);
    } else if (method == "POST" && path == "/audit") {
        std::string prompt;
        int n_predict = 32;
        float gate = 0.45f;
        JsonScanner scanner(body);
        scanner.parse_object([&](const std::string& key) {
            if (key == "prompt") {
                scanner.parse_string(prompt);
            } else if (key == "n_predict") {
                scanner.parse_int(n_predict);
            } else if (key == "gate") {
                double d = 0.45;
                if (scanner.parse_double(d)) gate = static_cast<float>(d);
            } else {
                scanner.skip_value();
            }
        });
        std::string resp = callbacks_.audit_fn
                               ? callbacks_.audit_fn(prompt, n_predict, gate)
                               : "{\"ok\":false,\"error\":\"unsupported\"}";
        send_json_response(client_fd, 200, "OK", resp);
    } else {
        send_json_response(client_fd, 404, "Not Found", "{\"error\":\"not found\"}");
    }

    ::close(client_fd);
}

}  // namespace promethevs::server
