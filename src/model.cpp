#include "model.h"

#include <cstring>
#include <sstream>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tw {

namespace {

constexpr char kMagic[4] = {'T', 'K', 'W', 'S'};
constexpr uint32_t kVersion = 1;

// Reads little-endian values from the buffer, checking bounds as it goes.
struct Reader {
    const char* data;
    size_t size;
    size_t pos = 0;

    template <typename T>
    T get() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, data + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string str(size_t n) {
        need(n);
        std::string s(data + pos, n);
        pos += n;
        return s;
    }
    void need(size_t n) const {
        if (pos + n > size) throw ModelError("model file is truncated");
    }
};

std::string shape_str(const std::vector<uint32_t>& s) {
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < s.size(); ++i) o << (i ? ", " : "") << s[i];
    o << "]";
    return o.str();
}

}  // namespace

struct Model::Mapping {
    const char* data = nullptr;
    size_t size = 0;
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE, mapping = nullptr;
#endif

    explicit Mapping(const std::string& path) {
#ifdef _WIN32
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath(static_cast<size_t>(wlen > 0 ? wlen : 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
        file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) throw ModelError("cannot open " + path);
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(file, &sz) || sz.QuadPart == 0) {
            CloseHandle(file);
            throw ModelError(path + " is empty or unreadable");
        }
        size = static_cast<size_t>(sz.QuadPart);
        mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping) data = static_cast<const char*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        if (!data) {
            if (mapping) CloseHandle(mapping);
            CloseHandle(file);
            throw ModelError("cannot map " + path);
        }
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw ModelError("cannot open " + path);
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size == 0) {
            ::close(fd);
            throw ModelError(path + " is empty or unreadable");
        }
        size = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) throw ModelError("cannot map " + path);
        data = static_cast<const char*>(p);
#endif
    }
    ~Mapping() {
#ifdef _WIN32
        UnmapViewOfFile(data);
        CloseHandle(mapping);
        CloseHandle(file);
#else
        munmap(const_cast<char*>(data), size);
#endif
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
};

Model Model::load(const std::string& path) {
    Model m;
    m.map_ = std::make_shared<Mapping>(path);
    m.base_ = m.map_->data;
    m.size_ = m.map_->size;

    Reader r{m.base_, m.size_};
    if (r.str(4) != std::string(kMagic, 4)) throw ModelError(path + " is not a .tw model");
    if (auto v = r.get<uint32_t>(); v != kVersion)
        throw ModelError("unsupported .tw version " + std::to_string(v));

    Config& c = m.config;
    c.dim = static_cast<int>(r.get<uint32_t>());
    c.hidden_dim = static_cast<int>(r.get<uint32_t>());
    c.n_layers = static_cast<int>(r.get<uint32_t>());
    c.n_heads = static_cast<int>(r.get<uint32_t>());
    c.n_kv_heads = static_cast<int>(r.get<uint32_t>());
    c.vocab_size = static_cast<int>(r.get<uint32_t>());
    c.max_seq_len = static_cast<int>(r.get<uint32_t>());
    c.tied_embeddings = r.get<uint32_t>() != 0;
    c.rope_theta = r.get<float>();
    c.norm_eps = r.get<float>();
    if (c.dim <= 0 || c.n_heads <= 0 || c.n_kv_heads <= 0 || c.dim % c.n_heads != 0 ||
        c.n_heads % c.n_kv_heads != 0 || c.head_dim() % 2 != 0 || c.n_layers <= 0 ||
        c.vocab_size <= 0 || c.max_seq_len <= 0)
        throw ModelError("model shape is inconsistent");

    uint32_t n = r.get<uint32_t>();
    for (uint32_t i = 0; i < n; ++i) {
        Tensor t;
        t.name = r.str(r.get<uint16_t>());
        auto dtype = r.get<uint8_t>();
        if (dtype > 1) throw ModelError(t.name + ": unsupported dtype " + std::to_string(dtype));
        t.dtype = static_cast<DType>(dtype);
        uint8_t ndim = r.get<uint8_t>();
        for (uint8_t d = 0; d < ndim; ++d) t.shape.push_back(r.get<uint32_t>());
        auto offset = r.get<uint64_t>();
        auto nbytes = r.get<uint64_t>();
        if (offset % 64 != 0 || offset + nbytes > m.size_ || nbytes != t.nbytes())
            throw ModelError(t.name + ": bad offset or size");
        t.data = m.base_ + offset;
        m.tensors_[t.name] = std::move(t);
    }

    const uint32_t dim = c.dim, hid = c.hidden_dim, q = c.n_heads * c.head_dim(),
                   kv = c.kv_dim(), vocab = c.vocab_size;
    m.tok_embeddings = m.expect("tok_embeddings", {vocab, dim});
    m.norm = m.expect("norm", {dim});
    m.output = c.tied_embeddings ? m.tok_embeddings : m.expect("output", {vocab, dim});
    for (int i = 0; i < c.n_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        m.layers.push_back(Layer{
            m.expect(p + "attn_norm", {dim}), m.expect(p + "wq", {q, dim}),
            m.expect(p + "wk", {kv, dim}), m.expect(p + "wv", {kv, dim}),
            m.expect(p + "wo", {dim, q}), m.expect(p + "ffn_norm", {dim}),
            m.expect(p + "w_gate", {hid, dim}), m.expect(p + "w_up", {hid, dim}),
            m.expect(p + "w_down", {dim, hid})});
    }
    return m;
}

const Tensor& Model::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw ModelError("missing tensor " + name);
    return it->second;
}

const float* Model::expect(const std::string& name, std::vector<uint32_t> shape) const {
    const Tensor& t = tensor(name);
    if (t.dtype != DType::F32) throw ModelError(name + " must be float32");
    if (t.shape != shape)
        throw ModelError(name + " has shape " + shape_str(t.shape) + ", expected " +
                         shape_str(shape));
    return static_cast<const float*>(t.data);
}

size_t Model::parameters() const {
    size_t n = 0;
    for (const auto& [_, t] : tensors_)
        if (t.dtype == DType::F32) n += t.numel();
    return n;
}

}  // namespace tw
