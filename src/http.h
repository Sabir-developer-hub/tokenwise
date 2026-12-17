// A minimal HTTP/1.1 server on plain sockets (Winsock or POSIX), enough to serve a JSON API
// with server-sent events: keep-alive, Content-Length request bodies, fixed-length or
// chunked responses, a thread per connection up to a limit, size limits and read
// timeouts so a slow or hostile client cannot hold the server.
#pragma once

#include <atomic>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tw::http {

struct Request {
    std::string method, target, path, version;
    std::vector<std::pair<std::string, std::string>> headers;  // names in lower case
    std::string body;
    std::string remote;  // client address
    const std::string* header(std::string_view lower_name) const;
};

// How a handler answers: either send() once, or begin_stream(), write() any number of
// times and end_stream().
class Responder {
  public:
    virtual ~Responder() = default;
    using Headers = std::vector<std::pair<std::string, std::string>>;
    virtual void send(int status, std::string_view content_type, std::string_view body,
                      const Headers& extra = {}) = 0;
    // Chunked transfer encoding. write() returns false once the client has gone.
    virtual bool begin_stream(int status, std::string_view content_type, const Headers& extra = {}) = 0;
    virtual bool write(std::string_view data) = 0;
    virtual void end_stream() = 0;
    virtual bool sent() const = 0;
};

using Handler = std::function<void(const Request&, Responder&)>;

struct Options {
    std::string host = "127.0.0.1";
    int port = 8080;               // 0 = any free port (see Server::port)
    int max_connections = 64;
    size_t max_header_bytes = 16 * 1024;
    size_t max_body_bytes = 4 * 1024 * 1024;
    int read_timeout_s = 30;       // per read, and how long an idle keep-alive lasts
};

class Server {
  public:
    Server(Options opts, Handler handler);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    // Bind and listen; throws std::runtime_error with the reason if that fails.
    void listen();
    int port() const { return port_; }
    // Accept connections until stop() (blocks).
    void run();
    void stop();

  private:
    Options opts_;
    Handler handler_;
    long long listener_ = -1;  // a SOCKET or file descriptor
    int port_ = 0;
    std::atomic<bool> stopping_{false};
    std::atomic<int> active_{0};

    void serve_connection(long long sock, std::string remote);
};

const char* status_text(int status);

}  // namespace tw::http
