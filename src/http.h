#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

struct HttpRequest {
    std::string method, path, body;
    std::string client;  // the address the connection came from
    std::map<std::string, std::string> headers;  // names in lower case
};

// Sends one response, either all at once or piece by piece.
class HttpResponse {
public:
    explicit HttpResponse(int socket) : socket_(socket) {}

    void send(int status, const std::string& type, std::string_view body);
    void start_stream(const std::string& type);
    // False when the client has gone away.
    bool write(std::string_view data);
    bool started() const { return started_; }

private:
    int socket_;
    bool started_ = false;
};

// A small HTTP/1.1 server. Each connection gets a thread and one request.
class HttpServer {
public:
    using Handler = std::function<void(const HttpRequest&, HttpResponse&)>;

    // Starts listening. Port 0 picks a free one. Throws std::runtime_error on failure.
    HttpServer(const std::string& host, int port, Handler handler);
    ~HttpServer() { stop(); }
    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    int port() const { return port_; }
    // Stops taking connections, then waits for the open ones to finish.
    void stop();

private:
    void accept_loop();
    void serve(int socket, const std::string& client);

    Handler handler_;
    int listener_ = -1;
    int port_ = 0;
    std::atomic<bool> stopping_{false};
    std::mutex mutex_;
    std::condition_variable closed_;
    int open_ = 0;
    std::thread thread_;
};
