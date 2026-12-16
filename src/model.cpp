#include "model.h"

#include <cstring>
#include <fstream>
#include <new>
#include <sstream>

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

void Model::Free::operator()(char* p) const { ::operator delete[](p, std::align_val_t(64)); }

Model Model::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw ModelError("cannot open " + path);
    Model m;
    m.size_ = static_cast<size_t>(f.tellg());
    m.buffer_.reset(static_cast<char*>(::operator new[](m.size_, std::align_val_t(64))));
    f.seekg(0);
    if (!f.read(m.buffer_.get(), static_cast<std::streamsize>(m.size_)))
        throw ModelError("cannot read " + path);

    Reader r{m.buffer_.get(), m.size_};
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
        t.data = m.buffer_.get() + offset;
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
