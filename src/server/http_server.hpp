#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace promethevs::server {

struct CompletionRequest {
    std::string prompt;
    std::vector<int32_t> prompt_ids;
    int n_predict = 160;
    bool stream = false;
    float scf_margin = -1.0f;
};

struct CompletionTimings {
    int prompt_n = 0;
    int predicted_n = 0;
    double predicted_per_second = 0.0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    long long overturns = 0;
};

struct EngineCallbacks {
    std::function<std::string()> health_fn;
    std::function<bool(const CompletionRequest&,
                       const std::function<bool(const std::string& piece)>& on_piece,
                       CompletionTimings& out_timings,
                       std::string& out_full_text)>
        complete_fn;
    std::function<std::string(const std::string& name)> state_save_fn;
    std::function<std::string(const std::string& name)> state_load_fn;
    std::function<std::string()> state_list_fn;
    std::function<std::string(const std::string& prompt, int n_predict, float gate)> audit_fn;
};

/**
 * Zero-dependency POSIX loopback (127.0.0.1) HTTP/1.1 + SSE server.
 * Completely decoupled from src/runtime via EngineCallbacks.
 */
class HttpServer {
public:
    HttpServer(uint16_t port, EngineCallbacks callbacks);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    bool start();
    void stop();

    bool is_running() const { return running_.load(); }
    uint16_t bound_port() const { return bound_port_.load(); }

private:
    void accept_loop();
    void handle_client(int client_fd);

    uint16_t requested_port_ = 8099;
    std::atomic<uint16_t> bound_port_{0};
    EngineCallbacks callbacks_;

    int listen_fd_ = -1;
    int wake_pipe_[2] = {-1, -1};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};

    std::thread accept_thread_;
    std::mutex workers_mu_;
    std::vector<std::thread> workers_;
};

}  // namespace promethevs::server
