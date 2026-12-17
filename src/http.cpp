#include "http.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
using socket_t = SOCKET;
#define TW_BAD_SOCKET INVALID_SOCKET
#define TW_CLOSE closesocket
#define TW_SEND_FLAGS 0
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using socket_t = int;
#define TW_BAD_SOCKET (-1)
#define TW_CLOSE ::close
#define TW_SEND_FLAGS MSG_NOSIGNAL
#endif

namespace tw::http {

const std::string* Request::header(std::string_view name) const {
    for (const auto& [k, v] : headers)
        if (k == name) return &v;
    return nullptr;
}

const char* status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        case 505: return "HTTP Version Not Supported";
        default: return "Unknown";
    }
}

namespace {

#ifdef _WIN32
struct WinsockInit {
    WinsockInit() {
        WSADATA d;
        if (WSAStartup(MAKEWORD(2, 2), &d) != 0) throw std::runtime_error("WSAStartup failed");
    }
    ~WinsockInit() { WSACleanup(); }
};
std::string last_error() { return "socket error " + std::to_string(WSAGetLastError()); }
#else
std::string last_error() { return std::strerror(errno); }
#endif

void set_timeout(socket_t s, int seconds) {
#ifdef _WIN32
    const DWORD ms = static_cast<DWORD>(seconds) * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof ms);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof ms);
#else
    timeval tv{seconds, 0};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
}

bool send_all(socket_t s, std::string_view data) {
    while (!data.empty()) {
        const int chunk = static_cast<int>(std::min<size_t>(data.size(), 1 << 20));
        const auto n = ::send(s, data.data(), chunk, TW_SEND_FLAGS);
        if (n <= 0) return false;
        data.remove_prefix(static_cast<size_t>(n));
    }
    return true;
}

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    return std::string(s);
}

// Reads requests off one connection; `buf` keeps bytes that arrived past the last request.
class Reader {
  public:
    Reader(socket_t s, const Options& o) : s_(s), o_(o) {}

    enum Result { Ok, Closed, Error };
    // On Error, status says what to answer (400, 408, 411, 413, 431, 505).
    Result next(Request& req, int& status) {
        size_t end;
        while ((end = buf_.find("\r\n\r\n")) == std::string::npos) {
            if (buf_.size() > o_.max_header_bytes) return status = 431, Error;
            const int r = fill();
            if (r == 0) return buf_.empty() ? Closed : (status = 400, Error);
            if (r < 0) return buf_.empty() ? Closed : (status = 408, Error);
        }
        if (end > o_.max_header_bytes) return status = 431, Error;
        const std::string head = buf_.substr(0, end);
        buf_.erase(0, end + 4);

        size_t line_end = head.find("\r\n");
        const std::string first = head.substr(0, line_end);
        const size_t a = first.find(' '), b = first.rfind(' ');
        if (a == std::string::npos || a == b) return status = 400, Error;
        req = Request{};
        req.method = first.substr(0, a);
        req.target = first.substr(a + 1, b - a - 1);
        req.version = first.substr(b + 1);
        if (req.version != "HTTP/1.1" && req.version != "HTTP/1.0") return status = 505, Error;
        req.path = req.target.substr(0, req.target.find('?'));
        while (line_end != std::string::npos) {
            const size_t start = line_end + 2;
            line_end = head.find("\r\n", start);
            const std::string line = head.substr(start, line_end == std::string::npos ? std::string::npos : line_end - start);
            const size_t colon = line.find(':');
            if (colon == std::string::npos || colon == 0) return status = 400, Error;
            req.headers.emplace_back(lower(line.substr(0, colon)), trim(std::string_view(line).substr(colon + 1)));
        }

        if (const auto* te = req.header("transfer-encoding"); te && lower(*te) != "identity")
            return status = 411, Error;  // chunked request bodies are not supported
        size_t length = 0;
        if (const auto* cl = req.header("content-length")) {
            if (cl->empty() || cl->size() > 12 || !std::all_of(cl->begin(), cl->end(), ::isdigit))
                return status = 400, Error;
            length = std::stoull(*cl);
            if (length > o_.max_body_bytes) return status = 413, Error;
        }
        while (buf_.size() < length) {
            const int r = fill();
            if (r <= 0) return status = r < 0 ? 408 : 400, Error;
        }
        req.body = buf_.substr(0, length);
        buf_.erase(0, length);
        return Ok;
    }

  private:
    socket_t s_;
    const Options& o_;
    std::string buf_;

    int fill() {  // >0 bytes read, 0 closed, <0 timeout or error
        char tmp[16384];
        const auto n = ::recv(s_, tmp, sizeof tmp, 0);
        if (n > 0) buf_.append(tmp, static_cast<size_t>(n));
        return n > 0 ? 1 : n == 0 ? 0 : -1;
    }
};

class SocketResponder : public Responder {
  public:
    SocketResponder(socket_t s, bool keep_alive) : s_(s), keep_alive_(keep_alive) {}

    void send(int status, std::string_view type, std::string_view body, const Headers& extra) override {
        if (sent_) return;
        sent_ = true;
        std::string out = head(status, type, extra);
        out += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
        out.append(body);
        ok_ = send_all(s_, out);
    }

    bool begin_stream(int status, std::string_view type, const Headers& extra) override {
        if (sent_) return false;
        sent_ = streaming_ = true;
        std::string out = head(status, type, extra);
        out += "Transfer-Encoding: chunked\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n\r\n";
        return ok_ = send_all(s_, out);
    }

    bool write(std::string_view data) override {
        if (!streaming_ || !ok_) return false;
        if (data.empty()) return true;  // an empty chunk would end the stream
        char size[20];
        std::snprintf(size, sizeof size, "%zx\r\n", data.size());
        std::string out = size;
        out.append(data);
        out += "\r\n";
        return ok_ = send_all(s_, out);
    }

    void end_stream() override {
        if (!streaming_) return;
        streaming_ = false;
        if (ok_) ok_ = send_all(s_, "0\r\n\r\n");
    }

    bool sent() const override { return sent_; }
    bool ok() const { return ok_ && !streaming_; }

  private:
    socket_t s_;
    bool keep_alive_, sent_ = false, streaming_ = false, ok_ = true;

    std::string head(int status, std::string_view type, const Headers& extra) const {
        std::string out = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\n";
        out += "Server: tokenwise\r\n";
        if (!type.empty()) out += "Content-Type: " + std::string(type) + "\r\n";
        for (const auto& [k, v] : extra) out += k + ": " + v + "\r\n";
        out += keep_alive_ ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
        return out;
    }
};

void send_error(socket_t s, int status) {
    const std::string body = std::string("{\"error\":{\"message\":\"") + status_text(status) +
                             "\",\"type\":\"invalid_request_error\"}}";
    SocketResponder r(s, false);
    r.send(status, "application/json", body, {});
}

}  // namespace

Server::Server(Options opts, Handler handler) : opts_(std::move(opts)), handler_(std::move(handler)) {
#ifdef _WIN32
    static WinsockInit winsock;  // once per process
#endif
}

Server::~Server() {
    if (listener_ != -1) TW_CLOSE(static_cast<socket_t>(listener_));
}

void Server::listen() {
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE | AI_NUMERICSERV;
    const std::string port = std::to_string(opts_.port);
    if (getaddrinfo(opts_.host.c_str(), port.c_str(), &hints, &res) != 0 || !res)
        throw std::runtime_error("cannot resolve host " + opts_.host);
    socket_t s = TW_BAD_SOCKET;
    std::string why;
    for (addrinfo* ai = res; ai; ai = ai->ai_next) {
        s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == TW_BAD_SOCKET) continue;
#ifdef _WIN32
        BOOL excl = TRUE;  // no other process may bind the same port
        setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&excl), sizeof excl);
#else
        int yes = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
#endif
        if (::bind(s, ai->ai_addr, static_cast<int>(ai->ai_addrlen)) == 0 && ::listen(s, 128) == 0) break;
        why = last_error();
        TW_CLOSE(s);
        s = TW_BAD_SOCKET;
    }
    freeaddrinfo(res);
    if (s == TW_BAD_SOCKET)
        throw std::runtime_error("cannot listen on " + opts_.host + ":" + port + " (" + why + ")");
    sockaddr_storage addr{};
    socklen_t len = sizeof addr;
    getsockname(s, reinterpret_cast<sockaddr*>(&addr), &len);
    port_ = addr.ss_family == AF_INET6 ? ntohs(reinterpret_cast<sockaddr_in6*>(&addr)->sin6_port)
                                       : ntohs(reinterpret_cast<sockaddr_in*>(&addr)->sin_port);
    listener_ = static_cast<long long>(s);
}

void Server::stop() {
    stopping_ = true;
    if (listener_ != -1) {
#ifdef _WIN32
        shutdown(static_cast<socket_t>(listener_), SD_BOTH);
#else
        shutdown(static_cast<socket_t>(listener_), SHUT_RDWR);  // wakes a blocked accept()
#endif
        TW_CLOSE(static_cast<socket_t>(listener_));
        listener_ = -1;
    }
}

void Server::run() {
    if (listener_ == -1) listen();
    while (!stopping_) {
        sockaddr_storage addr{};
        socklen_t len = sizeof addr;
        const socket_t c = ::accept(static_cast<socket_t>(listener_), reinterpret_cast<sockaddr*>(&addr), &len);
        if (c == TW_BAD_SOCKET) {
            if (stopping_) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));  // e.g. out of descriptors
            continue;
        }
        char host[INET6_ADDRSTRLEN] = "?";
        if (addr.ss_family == AF_INET)
            inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in*>(&addr)->sin_addr, host, sizeof host);
        else if (addr.ss_family == AF_INET6)
            inet_ntop(AF_INET6, &reinterpret_cast<sockaddr_in6*>(&addr)->sin6_addr, host, sizeof host);
        int yes = 1;  // stream tokens as they come, without Nagle's delay
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&yes), sizeof yes);
        set_timeout(c, opts_.read_timeout_s);
        if (active_ >= opts_.max_connections) {
            send_error(c, 503);
            TW_CLOSE(c);
            continue;
        }
        ++active_;
        std::thread([this, c, remote = std::string(host)] {
            serve_connection(static_cast<long long>(c), remote);
            --active_;
        }).detach();
    }
}

void Server::serve_connection(long long sock, std::string remote) {
    const auto s = static_cast<socket_t>(sock);
    Reader reader(s, opts_);
    for (;;) {
        Request req;
        int status = 0;
        const auto r = reader.next(req, status);
        if (r == Reader::Closed) break;
        if (r == Reader::Error) {
            send_error(s, status);
            break;
        }
        req.remote = remote;
        const auto* conn = req.header("connection");
        bool keep = req.version == "HTTP/1.1" ? !(conn && lower(*conn) == "close")
                                              : (conn && lower(*conn) == "keep-alive");
        if (stopping_) keep = false;
        SocketResponder resp(s, keep);
        try {
            handler_(req, resp);
            if (!resp.sent()) resp.send(500, "application/json", R"({"error":{"message":"no response","type":"server_error"}})", {});
        } catch (const std::exception& e) {
            std::fprintf(stderr, "handler error: %s\n", e.what());
            if (!resp.sent()) resp.send(500, "application/json", R"({"error":{"message":"internal error","type":"server_error"}})", {});
            else keep = false;
        }
        resp.end_stream();
        if (!keep || !resp.ok()) break;
    }
#ifdef _WIN32
    shutdown(s, SD_SEND);
#else
    shutdown(s, SHUT_WR);
#endif
    TW_CLOSE(s);
}

}  // namespace tw::http
