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
        if (dtype > 3) throw ModelError(t.name + ": unsupported dtype " + std::to_string(dtype));
        t.dtype = static_cast<DType>(dtype);
        uint8_t ndim = r.get<uint8_t>();
        for (uint8_t d = 0; d < ndim; ++d) t.shape.push_back(r.get<uint32_t>());
        auto offset = r.get<uint64_t>();
        auto nbytes = r.get<uint64_t>();
        if ((t.dtype == DType::Q8_0 || t.dtype == DType::Q4_0) &&
            (t.shape.size() != 2 || t.shape[1] % kBlock != 0))
            throw ModelError(t.name + ": quantized tensors must be matrices with rows in whole blocks");
        if (offset % 64 != 0 || offset + nbytes > m.size_ || nbytes != t.nbytes())
            throw ModelError(t.name + ": bad offset or size");
        t.data = m.base_ + offset;
        m.tensors_[t.name] = std::move(t);
    }

    const uint32_t dim = c.dim, hid = c.hidden_dim, q = c.n_heads * c.head_dim(),
                   kv = c.kv_dim(), vocab = c.vocab_size;
    m.tok_embeddings = m.matrix("tok_embeddings", vocab, dim);
    m.norm = m.expect("norm", {dim});
    m.output = c.tied_embeddings ? m.tok_embeddings : m.matrix("output", vocab, dim);
    for (int i = 0; i < c.n_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        m.layers.push_back(Layer{
            m.expect(p + "attn_norm", {dim}), m.matrix(p + "wq", q, dim),
            m.matrix(p + "wk", kv, dim), m.matrix(p + "wv", kv, dim),
            m.matrix(p + "wo", dim, q), m.expect(p + "ffn_norm", {dim}),
            m.matrix(p + "w_gate", hid, dim), m.matrix(p + "w_up", hid, dim),
            m.matrix(p + "w_down", dim, hid)});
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

Weight Model::matrix(const std::string& name, uint32_t rows, uint32_t cols) const {
    const Tensor& t = tensor(name);
    if (t.dtype == DType::U8) throw ModelError(name + " is not a weight matrix");
    if (t.shape != std::vector<uint32_t>{rows, cols})
        throw ModelError(name + " has shape " + shape_str(t.shape) + ", expected " +
                         shape_str({rows, cols}));
    return Weight{t.data, t.dtype, static_cast<int>(rows), static_cast<int>(cols)};
}

size_t row_bytes(DType t, size_t cols) {
    switch (t) {
        case DType::F32: return cols * 4;
        case DType::U8: return cols;
        case DType::Q8_0: return cols / kBlock * (4 + kBlock);
        case DType::Q4_0: return cols / kBlock * (4 + kBlock / 2);
    }
    return 0;
}

const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32: return "f32";
        case DType::U8: return "u8";
        case DType::Q8_0: return "q8_0";
        case DType::Q4_0: return "q4_0";
    }
    return "?";
}

size_t Tensor::nbytes() const {
    if (shape.empty()) return 0;
    const size_t cols = shape.back();
    return numel() / cols * row_bytes(dtype, cols);
}

std::string Model::formats() const {
    const std::string layer = dtype_name(layers.at(0).wq.type), emb = dtype_name(tok_embeddings.type);
    if (layer == emb) return layer;
    return layer + " layers, " + emb + " embeddings";
}

size_t Model::parameters() const {
    size_t n = 0;
    for (const auto& [_, t] : tensors_)
        if (t.dtype != DType::U8) n += t.numel();
    return n;
}

}  // namespace tw
