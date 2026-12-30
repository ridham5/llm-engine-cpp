#include "ops.h"

#include <algorithm>
#include <cmath>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define HAS_NEON 1
#else
#define HAS_NEON 0
#endif

bool simd_available() { return HAS_NEON; }

namespace {

float dot_scalar(const float* a, const float* b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

float dot_i8_scalar(const int8_t* a, const float* a_scales, const int8_t* b,
                    const float* b_scales, int n) {
    float sum = 0.0f;
    for (int g = 0; g < n / kGroupSize; ++g) {
        int32_t group = 0;
        for (int i = 0; i < kGroupSize; ++i) {
            group += int32_t{a[g * kGroupSize + i]} * b[g * kGroupSize + i];
        }
        sum += static_cast<float>(group) * a_scales[g] * b_scales[g];
    }
    return sum;
}

#if HAS_NEON

// Four running totals of four floats: 16 multiply-adds per step. Using several
// totals lets the CPU overlap them instead of waiting for each one to finish.
float dot_neon(const float* a, const float* b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

// Adds up 16 int8 products into four int32 totals.
int32x4_t add_products(int32x4_t sum, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(sum, a, b);
#else
    sum = vpadalq_s16(sum, vmull_s8(vget_low_s8(a), vget_low_s8(b)));
    return vpadalq_s16(sum, vmull_high_s8(a, b));
#endif
}

float dot_i8_neon(const int8_t* a, const float* a_scales, const int8_t* b,
                  const float* b_scales, int n) {
    static_assert(kGroupSize == 32);
    float32x4_t sum = vdupq_n_f32(0);
    for (int g = 0; g < n / kGroupSize; ++g, a += 32, b += 32) {
        int32x4_t group = vdupq_n_s32(0);
        group = add_products(group, vld1q_s8(a), vld1q_s8(b));
        group = add_products(group, vld1q_s8(a + 16), vld1q_s8(b + 16));
        sum = vfmaq_n_f32(sum, vcvtq_f32_s32(group), a_scales[g] * b_scales[g]);
    }
    return vaddvq_f32(sum);
}

#endif

}  // namespace

float dot(const float* a, const float* b, int n, [[maybe_unused]] Kernel kernel) {
#if HAS_NEON
    if (kernel == Kernel::Simd) return dot_neon(a, b, n);
#endif
    return dot_scalar(a, b, n);
}

float dot_i8(const int8_t* a, const float* a_scales, const int8_t* b, const float* b_scales,
             int n, [[maybe_unused]] Kernel kernel) {
#if HAS_NEON
    if (kernel == Kernel::Simd) return dot_i8_neon(a, a_scales, b, b_scales, n);
#endif
    return dot_i8_scalar(a, a_scales, b, b_scales, n);
}

void add_scaled(float* y, const float* x, float scale, int n, [[maybe_unused]] Kernel kernel) {
    int i = 0;
#if HAS_NEON
    if (kernel == Kernel::Simd) {
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vld1q_f32(x + i), scale));
        }
    }
#endif
    for (; i < n; ++i) y[i] += scale * x[i];
}

void quantize_groups(const float* x, size_t n, int8_t* values, float* scales) {
    for (size_t start = 0; start < n; start += kGroupSize) {
        const size_t end = std::min(n, start + kGroupSize);
        float largest = 0.0f;
        for (size_t i = start; i < end; ++i) largest = std::max(largest, std::fabs(x[i]));
        const float scale = largest / 127.0f;
        const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
        scales[start / kGroupSize] = scale;
        for (size_t i = start; i < end; ++i) {
            values[i] = static_cast<int8_t>(std::clamp(std::nearbyint(x[i] * inverse), -127.0f, 127.0f));
        }
    }
}

void dequantize_groups(const int8_t* values, const float* scales, size_t n, float* x) {
    for (size_t i = 0; i < n; ++i) x[i] = values[i] * scales[i / kGroupSize];
}

void Input::set(const float* x, int size, int count, bool quantized) {
    f32_ = x;
    count_ = count;
    if (quantized) quantize_groups(x, static_cast<size_t>(size) * count, i8_.data(), scales_.data());
}

void matmul(float* out, const Matrix& m, const Input& x, ThreadPool& pool, Kernel kernel) {
    // Smallest piece worth handing to a thread, in multiplications.
    constexpr int kMinWork = 32 * 1024;
    const int count = x.count();
    const int grain = std::max(1, kMinWork / (m.cols * count));
    const size_t cols = m.cols;
    const size_t groups = cols / kGroupSize;

    if (m.quantized()) {
        pool.parallel_for(m.rows, grain, [&](int begin, int end) {
            for (size_t r = begin; r < static_cast<size_t>(end); ++r) {
                for (int i = 0; i < count; ++i) {
                    out[static_cast<size_t>(i) * m.rows + r] =
                        dot_i8(m.i8 + r * cols, m.scales + r * groups, x.i8() + i * cols,
                               x.scales() + i * groups, m.cols, kernel);
                }
            }
        });
    } else {
        pool.parallel_for(m.rows, grain, [&](int begin, int end) {
            for (size_t r = begin; r < static_cast<size_t>(end); ++r) {
                for (int i = 0; i < count; ++i) {
                    out[static_cast<size_t>(i) * m.rows + r] =
                        dot(m.f32 + r * cols, x.f32() + i * cols, m.cols, kernel);
                }
            }
        });
    }
}

void softmax(float* x, int n) {
    // Subtracting the largest value first keeps exp() from overflowing.
    const float largest = *std::max_element(x, x + n);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - largest);
        sum += x[i];
    }
    for (int i = 0; i < n; ++i) x[i] /= sum;
}

void rms_norm(float* out, const float* x, const float* weight, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(sum / n + 1e-5f);
    for (int i = 0; i < n; ++i) out[i] = weight[i] * x[i] * scale;
}
