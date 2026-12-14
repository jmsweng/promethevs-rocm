#include "server/http_server.hpp"

#include <arpa/inet.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace {

std::string http_request(uint16_t port, const std::string& raw_req) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);

    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { std::fprintf(stderr, "connect failed\n"); ::close(fd); return ""; }

    std::size_t sent = 0;
    while (sent < raw_req.size()) {
        ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
        assert(n > 0);
        sent += static_cast<std::size_t>(n);
    }

    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    return resp;
}

std::string make_get(uint16_t port, const std::string& path) {
    return "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
           "\r\nConnection: close\r\n\r\n";
}

std::string make_post(uint16_t port, const std::string& path, const std::string& body) {
    return "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
           "\r\nContent-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
}

}  // namespace

int main() {
    using namespace promethevs::server;

    EngineCallbacks cb;
    cb.health_fn = []() -> std::string {
        return "{\"status\":\"ok\",\"backend\":\"mock\"}";
    };
    cb.complete_fn = [](const CompletionRequest& req,
                        const std::function<bool(const std::string&)>& on_piece,
                        CompletionTimings& out_timings,
                        std::string& out_full_text) -> bool {
        out_timings.prompt_n = req.prompt_ids.empty() ? 4 : static_cast<int>(req.prompt_ids.size());
        out_timings.predicted_n = 3;
        out_timings.predicted_per_second = 123.45;
        out_timings.prefill_s = 0.01;
        out_timings.decode_s = 0.0243;
        out_timings.overturns = 1;

        std::vector<std::string> pieces = {"Hello", ", ", "world!"};
        out_full_text.clear();
        for (const auto& p : pieces) {
            out_full_text += p;
            if (req.stream && on_piece) {
                if (!on_piece(p)) return false;
            }
        }
        return true;
    };
    cb.state_save_fn = [](const std::string& name) -> std::string {
        return "{\"ok\":true,\"saved\":\"" + name + "\"}";
    };
    cb.state_load_fn = [](const std::string& name) -> std::string {
        return "{\"ok\":true,\"loaded\":\"" + name + "\"}";
    };
    cb.state_list_fn = []() -> std::string {
        return "{\"states\":[\"slot0\"]}";
    };
    cb.audit_fn = [](const std::string& prompt, int n_predict, float gate) -> std::string {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"ok\":true,\"prompt_len\":%zu,\"n_predict\":%d,\"gate\":%.2f,\"overturns\":0}",
                      prompt.size(), n_predict, gate);
        return std::string(buf);
    };

    HttpServer server(0, cb);
    if (!server.start()) { std::fprintf(stderr, "server.start failed\n"); return 1; }
    uint16_t port = server.bound_port();
    assert(port != 0);

    // 1. GET /health
    {
        std::string r = http_request(port, make_get(port, "/health"));
        assert(r.find("HTTP/1.1 200 OK") == 0);
        assert(r.find("\"status\":\"ok\"") != std::string::npos);
        assert(r.find("\"backend\":\"mock\"") != std::string::npos);
    }

    // 2. POST /completion (non-streaming)
    {
        std::string r = http_request(
            port, make_post(port, "/completion",
                            "{\"prompt\":\"hi\",\"n_predict\":8,\"stream\":false}"));
        assert(r.find("HTTP/1.1 200 OK") == 0);
        assert(r.find("\"content\":\"Hello, world!\"") != std::string::npos);
        assert(r.find("\"timings\":{") != std::string::npos);
        assert(r.find("\"predicted_n\":3") != std::string::npos);
        assert(r.find("\"overturns\":1") != std::string::npos);
    }

    // 3. POST /completion (SSE streaming)
    {
        std::string r = http_request(
            port, make_post(port, "/completion",
                            "{\"prompt_ids\":[1,2,3],\"n_predict\":8,\"stream\":true}"));
        assert(r.find("HTTP/1.1 200 OK") == 0);
        assert(r.find("Content-Type: text/event-stream") != std::string::npos);
        assert(r.find("data: {\"content\":\"Hello\",\"stop\":false}\n\n") != std::string::npos);
        assert(r.find("data: {\"content\":\", \",\"stop\":false}\n\n") != std::string::npos);
        assert(r.find("data: {\"content\":\"world!\",\"stop\":false}\n\n") != std::string::npos);
        assert(r.find("data: {\"content\":\"\",\"stop\":true,\"timings\":{") != std::string::npos);
    }

    // 4. POST /state/save & GET /state/list
    {
        std::string r1 = http_request(
            port, make_post(port, "/state/save", "{\"name\":\"slot0\"}"));
        assert(r1.find("HTTP/1.1 200 OK") == 0);
        assert(r1.find("\"saved\":\"slot0\"") != std::string::npos);

        std::string r2 = http_request(port, make_get(port, "/state/list"));
        assert(r2.find("HTTP/1.1 200 OK") == 0);
        assert(r2.find("\"states\":[\"slot0\"]") != std::string::npos);
    }

    // 5. POST /audit
    {
        std::string r = http_request(
            port, make_post(port, "/audit",
                            "{\"prompt\":\"test audit\",\"n_predict\":16,\"gate\":0.45}"));
        assert(r.find("HTTP/1.1 200 OK") == 0);
        assert(r.find("\"ok\":true") != std::string::npos);
        assert(r.find("\"n_predict\":16") != std::string::npos);
    }

    server.stop();
    std::printf("test_http_server: ALL PASSED (port=%u)\n", static_cast<unsigned>(port));
    return 0;
}
