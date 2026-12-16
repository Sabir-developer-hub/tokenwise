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

enum class DType : uint8_t { F32 = 0, U8 = 1 };

struct Tensor {
    std::string name;
    DType dtype = DType::F32;
    std::vector<uint32_t> shape;
    const void* data = nullptr;

    size_t nbytes() const { return numel() * (dtype == DType::F32 ? 4 : 1); }
    size_t numel() const {
        size_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

class ModelError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

struct Layer {
    const float *attn_norm, *wq, *wk, *wv, *wo, *ffn_norm, *w_gate, *w_up, *w_down;
};

class Model {
  public:
    static Model load(const std::string& path);

    Config config;
    std::vector<Layer> layers;
    const float* tok_embeddings = nullptr;
    const float* norm = nullptr;
    const float* output = nullptr;  // == tok_embeddings when tied

    const Tensor& tensor(const std::string& name) const;
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    size_t bytes() const { return size_; }
    size_t parameters() const;

  private:
    // The file is memory-mapped: loading is instant, the OS pages weights in as they are
    // first used, and several processes running the same model share one copy.
    struct Mapping;
    std::shared_ptr<Mapping> map_;
    const char* base_ = nullptr;
    size_t size_ = 0;
    std::unordered_map<std::string, Tensor> tensors_;

    const float* expect(const std::string& name, std::vector<uint32_t> shape) const;
};

}  // namespace tw
