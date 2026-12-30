#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "model.h"
#include "thread_pool.h"

// int8 values share one scale per group of this many numbers.
inline constexpr int kGroupSize = 32;

// Which version of the inner loop to run.
enum class Kernel { Scalar, Simd };

// True when this build has NEON. Otherwise Kernel::Simd falls back to scalar.
bool simd_available();

float dot(const float* a, const float* b, int n, Kernel kernel);

// Dot product of two int8 vectors. `n` must be a multiple of kGroupSize.
float dot_i8(const int8_t* a, const float* a_scales, const int8_t* b, const float* b_scales,
             int n, Kernel kernel);

// y += scale * x
void add_scaled(float* y, const float* x, float scale, int n, Kernel kernel);

// Each group is stored as round(value / scale), with scale = max(|value|) / 127.
void quantize_groups(const float* x, size_t n, int8_t* values, float* scales);
void dequantize_groups(const int8_t* values, const float* scales, size_t n, float* x);

// A vector ready to multiply: the float32 numbers, plus an int8 copy when needed.
class Input {
public:
    explicit Input(int max_size) : i8_(max_size), scales_(max_size / kGroupSize + 1) {}
    void set(const float* x, int n, bool quantized);

    const float* f32() const { return f32_; }
    const int8_t* i8() const { return i8_.data(); }
    const float* scales() const { return scales_.data(); }

private:
    const float* f32_ = nullptr;
    std::vector<int8_t> i8_;
    std::vector<float> scales_;
};

// out = m * x, with the rows shared between threads.
void matmul(float* out, const Matrix& m, const Input& x, ThreadPool& pool, Kernel kernel);

void softmax(float* x, int n);
void rms_norm(float* out, const float* x, const float* weight, int n);
