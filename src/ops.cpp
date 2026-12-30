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

int32x4_t group_products(const int8_t* a, const int8_t* b) {
    static_assert(kGroupSize == 32);
    const int32x4_t half = add_products(vdupq_n_s32(0), vld1q_s8(a), vld1q_s8(b));
    return add_products(half, vld1q_s8(a + 16), vld1q_s8(b + 16));
}

float dot_i8_neon(const int8_t* a, const float* a_scales, const int8_t* b,
                  const float* b_scales, int n) {
    float sum = 0.0f;
    for (int g = 0; g < n / kGroupSize; ++g, a += kGroupSize, b += kGroupSize) {
        const float group = static_cast<float>(vaddvq_s32(group_products(a, b)));
        sum = std::fma(group, a_scales[g] * b_scales[g], sum);
    }
    return sum;
}

// Turns four sets of partial totals into one vector holding the four totals.
float32x4_t four_totals(const int32x4_t (&t)[4]) {
    return vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3])));
}

float32x4_t every_nth(const float* x, size_t n) {
    float32x4_t v = vld1q_dup_f32(x);
    v = vld1q_lane_f32(x + n, v, 1);
    v = vld1q_lane_f32(x + 2 * n, v, 2);
    return vld1q_lane_f32(x + 3 * n, v, 3);
}

// Four dot products at once: rows m to m + 3 with one vector. A single dot product
// spends most of its time waiting for its own running total, so the CPU has room
// to work on others meanwhile. The rounding is the same as in dot_i8_neon.
void dot_i8_four_rows(float* out, const int8_t* m, const float* m_scales, const int8_t* x,
                      const float* x_scales, size_t n) {
    const size_t groups = n / kGroupSize;
    float32x4_t sums = vdupq_n_f32(0);
    for (size_t g = 0; g < groups; ++g, m += kGroupSize, x += kGroupSize) {
        const int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16);
        int32x4_t totals[4];
        for (size_t r = 0; r < 4; ++r) {
            const int8_t* row = m + r * n;
            totals[r] = add_products(vdupq_n_s32(0), vld1q_s8(row), x0);
            totals[r] = add_products(totals[r], vld1q_s8(row + 16), x1);
        }
        const float32x4_t scales = vmulq_n_f32(every_nth(m_scales + g, groups), x_scales[g]);
        sums = vfmaq_f32(sums, four_totals(totals), scales);
    }
    vst1q_f32(out, sums);
}

// Eight at once: two rows with four vectors. out[r][v] is row r with vector v.
void dot_i8_two_by_four(float (&out)[2][4], const int8_t* m, const float* m_scales,
                        const int8_t* x, const float* x_scales, size_t n) {
    const size_t groups = n / kGroupSize;
    float32x4_t sums0 = vdupq_n_f32(0), sums1 = sums0;
    for (size_t g = 0; g < groups; ++g, m += kGroupSize, x += kGroupSize) {
        const int8x16_t a0 = vld1q_s8(m), a1 = vld1q_s8(m + 16);
        const int8x16_t b0 = vld1q_s8(m + n), b1 = vld1q_s8(m + n + 16);
        int32x4_t totals0[4], totals1[4];
        for (size_t v = 0; v < 4; ++v) {
            const int8x16_t x0 = vld1q_s8(x + v * n), x1 = vld1q_s8(x + v * n + 16);
            totals0[v] = add_products(add_products(vdupq_n_s32(0), a0, x0), a1, x1);
            totals1[v] = add_products(add_products(vdupq_n_s32(0), b0, x0), b1, x1);
        }
        const float32x4_t scales = every_nth(x_scales + g, groups);
        sums0 = vfmaq_f32(sums0, four_totals(totals0), vmulq_n_f32(scales, m_scales[g]));
        sums1 = vfmaq_f32(sums1, four_totals(totals1), vmulq_n_f32(scales, m_scales[g + groups]));
    }
    vst1q_f32(out[0], sums0);
    vst1q_f32(out[1], sums1);
}

// Rows begin to end of an int8 matmul, in the biggest tiles that fit.
void matmul_i8_neon(float* out, const Matrix& m, const Input& x, size_t begin, size_t end) {
    const size_t cols = m.cols, groups = cols / kGroupSize, count = x.count();
    auto at = [&](size_t v, size_t r) -> float& { return out[v * m.rows + r]; };
    const size_t tiled = count / 4 * 4;
    size_t r = begin;
    for (; tiled > 0 && r + 2 <= end; r += 2) {
        for (size_t v = 0; v < tiled; v += 4) {
            float tile[2][4];
            dot_i8_two_by_four(tile, m.i8 + r * cols, m.scales + r * groups, x.i8() + v * cols,
                               x.scales() + v * groups, cols);
            for (size_t i = 0; i < 4; ++i) {
                at(v + i, r) = tile[0][i];
                at(v + i, r + 1) = tile[1][i];
            }
        }
    }
    for (; tiled > 0 && r < end; ++r) {
        for (size_t v = 0; v < tiled; ++v) {
            at(v, r) = dot_i8_neon(m.i8 + r * cols, m.scales + r * groups, x.i8() + v * cols,
                                   x.scales() + v * groups, m.cols);
        }
    }
    for (size_t v = tiled; v < count; ++v) {
        const int8_t* vector = x.i8() + v * cols;
        const float* scales = x.scales() + v * groups;
        for (r = begin; r + 4 <= end; r += 4) {
            dot_i8_four_rows(&at(v, r), m.i8 + r * cols, m.scales + r * groups, vector, scales, cols);
        }
        for (; r < end; ++r) {
            at(v, r) = dot_i8_neon(m.i8 + r * cols, m.scales + r * groups, vector, scales, m.cols);
        }
    }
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
        size_t i = start;
        float largest = 0.0f;
#if HAS_NEON
        float32x4_t most = vdupq_n_f32(0);
        for (; i + 4 <= end; i += 4) most = vmaxq_f32(most, vabsq_f32(vld1q_f32(x + i)));
        largest = vmaxvq_f32(most);
#endif
        for (; i < end; ++i) largest = std::max(largest, std::fabs(x[i]));
        const float scale = largest / 127.0f;
        const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
        scales[start / kGroupSize] = scale;
        i = start;
#if HAS_NEON
        // Eight at a time. Rounds the same way as nearbyint, and can't pass +-127.
        for (; i + 8 <= end; i += 8) {
            const int32x4_t low = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i), inverse));
            const int32x4_t high = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4), inverse));
            vst1_s8(values + i, vqmovn_s16(vcombine_s16(vqmovn_s32(low), vqmovn_s32(high))));
        }
#endif
        for (; i < end; ++i) {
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
    // Whole tiles of four rows, see matmul_i8_neon.
    const int grain = std::max(8, kMinWork / (m.cols * count) / 4 * 4);
    const size_t cols = m.cols;
    const size_t groups = cols / kGroupSize;

    if (m.quantized()) {
        pool.parallel_for(m.rows, grain, [&](int begin, int end) {
#if HAS_NEON
            if (kernel == Kernel::Simd) return matmul_i8_neon(out, m, x, begin, end);
#endif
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
