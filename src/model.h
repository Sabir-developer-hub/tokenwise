// The .tw model file: a header, the model's shape, a table of named tensors, and their
// data, 64-byte aligned. Written by python/reference.py (and, later, the Hugging Face
// exporter).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tw {

struct Config {
    int dim = 0;
    int hidden_dim = 0;
    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int vocab_size = 0;
    int max_seq_len = 0;
    bool tied_embeddings = false;
    float rope_theta = 10000.0f;
    float norm_eps = 1e-5f;

    int head_dim() const { return dim / n_heads; }
    int kv_dim() const { return n_kv_heads * head_dim(); }
};

// F32: plain floats. U8: raw bytes (the tokenizer). Q8_0 and Q4_0: weights in blocks of
// 32 values, each block a float32 scale followed by 32 int8 values (Q8_0, 36 bytes) or 32
// packed 4-bit values (Q4_0, 20 bytes); see python/reference.py for the exact layout.
enum class DType : uint8_t { F32 = 0, U8 = 1, Q8_0 = 2, Q4_0 = 3 };

constexpr int kBlock = 32;
size_t row_bytes(DType t, size_t cols);  // bytes one row of `cols` values takes
const char* dtype_name(DType t);

struct Tensor {
    std::string name;
    DType dtype = DType::F32;
    std::vector<uint32_t> shape;
    const void* data = nullptr;

    size_t nbytes() const;
    size_t numel() const {
        size_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

// A weight matrix [rows, cols] in any of the matrix formats.
struct Weight {
    const void* data = nullptr;
    DType type = DType::F32;
    int rows = 0, cols = 0;

    const uint8_t* row(int r) const {
        return static_cast<const uint8_t*>(data) + static_cast<size_t>(r) * row_bytes(type, cols);
    }
};

class ModelError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

struct Layer {
    const float* attn_norm;
    Weight wq, wk, wv, wo;
    const float* ffn_norm;
    Weight w_gate, w_up, w_down;
};

class Model {
  public:
    static Model load(const std::string& path);

    Config config;
    std::vector<Layer> layers;
    Weight tok_embeddings;
    const float* norm = nullptr;
    Weight output;  // the embeddings again when they are tied

    const Tensor& tensor(const std::string& name) const;
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    size_t bytes() const { return size_; }
    size_t parameters() const;
    std::string formats() const;  // e.g. "q4_0 layers, q8_0 embeddings"

  private:
    // The file is memory-mapped: loading is instant, the OS pages weights in as they are
    // first used, and several processes running the same model share one copy.
    struct Mapping;
    std::shared_ptr<Mapping> map_;
    const char* base_ = nullptr;
    size_t size_ = 0;
    std::unordered_map<std::string, Tensor> tensors_;

    const float* expect(const std::string& name, std::vector<uint32_t> shape) const;
    Weight matrix(const std::string& name, uint32_t rows, uint32_t cols) const;
};

}  // namespace tw
