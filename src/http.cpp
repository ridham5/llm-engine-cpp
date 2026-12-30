#include "http.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {

constexpr size_t kMaxHeaders = 16 * 1024;
constexpr size_t kMaxBody = 256 * 1024;
constexpr int kMaxConnections = 256;
constexpr int kTimeoutSeconds = 10;

struct HttpError : std::runtime_error {
    HttpError(int s, const char* message) : std::runtime_error(message), status(s) {}
    int status;
};

const char* reason(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 413: return "Content Too Large";
        case 429: return "Too Many Requests";
        case 503: return "Service Unavailable";
        default: return "Internal Server Error";
    }
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c);
    });
    return s;
}

std::string trim(const std::string& s) {
    const size_t begin = s.find_first_not_of(" \t");
    if (begin == std::string::npos) return "";
    return s.substr(begin, s.find_last_not_of(" \t") - begin + 1);
}

// Reads one request. The whole request has to arrive before the deadline, so a
// client can't hold a thread by sending one byte at a time.
HttpRequest read_request(int socket) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(kTimeoutSeconds);
    std::string data;
    auto read_more = [&] {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now());
        pollfd waiting{socket, POLLIN, 0};
        if (left.count() <= 0 || poll(&waiting, 1, static_cast<int>(left.count())) <= 0) {
            throw HttpError(408, "request took too long");
        }
        char buffer[4096];
        const ssize_t n = recv(socket, buffer, sizeof(buffer), 0);
        if (n <= 0) throw HttpError(400, "connection closed early");
        data.append(buffer, static_cast<size_t>(n));
    };

    size_t end;
    while ((end = data.find("\r\n\r\n")) == std::string::npos) {
        if (data.size() > kMaxHeaders) throw HttpError(413, "headers are too large");
        read_more();
    }

    HttpRequest request;
    size_t line_end = data.find("\r\n");
    const std::string first = data.substr(0, line_end);
    const size_t a = first.find(' ');
    const size_t b = first.find(' ', a == std::string::npos ? a : a + 1);
    if (a == std::string::npos || b == std::string::npos || !first.substr(b + 1).starts_with("HTTP/1.")) {
        throw HttpError(400, "not an HTTP/1.1 request");
    }
    request.method = first.substr(0, a);
    request.path = first.substr(a + 1, b - a - 1);
    request.path = request.path.substr(0, request.path.find('?'));

    while (line_end < end) {
        const size_t start = line_end + 2;
        line_end = data.find("\r\n", start);
        const std::string line = data.substr(start, line_end - start);
        const size_t colon = line.find(':');
        if (colon == std::string::npos) throw HttpError(400, "bad header");
        request.headers[lower(line.substr(0, colon))] = trim(line.substr(colon + 1));
    }

    if (request.headers.contains("transfer-encoding")) {
        throw HttpError(400, "send a Content-Length instead of chunks");
    }
    size_t length = 0;
    if (const auto found = request.headers.find("content-length"); found != request.headers.end()) {
        const std::string& text = found->second;
        const auto [p, error] = std::from_chars(text.data(), text.data() + text.size(), length);
        if (error != std::errc() || p != text.data() + text.size()) {
            throw HttpError(400, "bad Content-Length");
        }
    }
    if (length > kMaxBody) throw HttpError(413, "body is too large");
    while (data.size() < end + 4 + length) read_more();
    request.body = data.substr(end + 4, length);
    return request;
}

}  // namespace

bool HttpResponse::write(std::string_view data) {
    while (!data.empty()) {
        const ssize_t n = ::send(socket_, data.data(), data.size(), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        data.remove_prefix(static_cast<size_t>(n));
    }
    return true;
}

void HttpResponse::send(int status, const std::string& type, std::string_view body) {
    started_ = true;
    std::string response = "HTTP/1.1 " + std::to_string(status) + " " + reason(status) +
                           "\r\nContent-Type: " + type +
                           "\r\nContent-Length: " + std::to_string(body.size()) +
                           "\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n";
    response += body;
    write(response);
}

void HttpResponse::start_stream(const std::string& type) {
    started_ = true;
    write("HTTP/1.1 200 OK\r\nContent-Type: " + type +
          "\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n");
}

HttpServer::HttpServer(const std::string& host, int port, Handler handler)
    : handler_(std::move(handler)) {
    std::signal(SIGPIPE, SIG_IGN);  // a client leaving must not end the program
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1) {
        throw std::runtime_error("Bad address " + host);
    }
    listener_ = socket(AF_INET, SOCK_STREAM, 0);
    const int on = 1;
    setsockopt(listener_, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    socklen_t size = sizeof(address);
    if (listener_ < 0 || bind(listener_, reinterpret_cast<sockaddr*>(&address), size) != 0 ||
        listen(listener_, 128) != 0 ||
        getsockname(listener_, reinterpret_cast<sockaddr*>(&address), &size) != 0) {
        const std::string why = std::strerror(errno);
        if (listener_ >= 0) close(listener_);
        throw std::runtime_error("Could not listen on port " + std::to_string(port) + ": " + why);
    }
    port_ = ntohs(address.sin_port);
    thread_ = std::thread([this] { accept_loop(); });
}

void HttpServer::stop() {
    if (stopping_.exchange(true)) return;
    thread_.join();
    close(listener_);
    std::unique_lock lock(mutex_);
    closed_.wait(lock, [&] { return open_ == 0; });
}

void HttpServer::accept_loop() {
    while (!stopping_.load()) {
        pollfd waiting{listener_, POLLIN, 0};
        if (poll(&waiting, 1, 100) <= 0) continue;
        sockaddr_in from{};
        socklen_t from_size = sizeof(from);
        const int client = accept(listener_, reinterpret_cast<sockaddr*>(&from), &from_size);
        if (client < 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        char address[INET_ADDRSTRLEN] = "";
        inet_ntop(AF_INET, &from.sin_addr, address, sizeof(address));
        const int on = 1;
        const timeval timeout{kTimeoutSeconds, 0};
        setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
        setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        {
            std::lock_guard lock(mutex_);
            if (open_ >= kMaxConnections) {
                close(client);
                continue;
            }
            ++open_;
        }
        try {
            std::thread([this, client, name = std::string(address)] {
                serve(client, name);
                shutdown(client, SHUT_WR);
                close(client);
                // Notify while locked: after this, stop() may destroy the server.
                std::lock_guard lock(mutex_);
                --open_;
                closed_.notify_all();
            }).detach();
        } catch (const std::system_error&) {  // out of threads
            close(client);
            std::lock_guard lock(mutex_);
            --open_;
        }
    }
}

void HttpServer::serve(int socket, const std::string& client) {
    HttpResponse response(socket);
    try {
        HttpRequest request = read_request(socket);
        request.client = client;
        handler_(request, response);
    } catch (const HttpError& e) {
        if (!response.started()) response.send(e.status, "text/plain", std::string(e.what()) + "\n");
    } catch (const std::exception& e) {
        std::cerr << "Request failed: " << e.what() << "\n";
        if (!response.started()) response.send(500, "text/plain", "internal error\n");
    }
}
