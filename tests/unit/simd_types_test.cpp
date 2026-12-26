#include <gtest/gtest.h>

#include <keisan/simd/complex.hpp>
#include <keisan/simd/half.hpp>
#include <keisan/simd/integers.hpp>

#include "../support/zero_malloc.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

    template<typename T>
    void test_complex_simd_suite() {
        using C = std::complex<T>;
        using V = keisan::simd::SimdVec<C>;
        using R = keisan::simd::SimdVec<T>;
        constexpr std::size_t W = V::width;

        static_assert(keisan::simd::SimdTraits<C>::width == W);
        static_assert(keisan::simd::SimdTraits<C>::is_supported == keisan::simd::SimdTraits<T>::is_supported);
        static_assert(V::size() == W);

        // Unaligned loadu / storeu at many offsets (exercises SSE2/AVX/AVX-512 shuffles & NEON vld2q/vst2q)
        std::vector<C> buf(W + 32);
        for (std::size_t i = 0; i < buf.size(); ++i) {
            buf[i] = C(static_cast<T>(i) * T{1.25} - T{3.5}, static_cast<T>(i) * T{-0.75} + T{2.25});
        }
        std::vector<C> out(W + 32, C(T{0}, T{0}));
        using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        {
            ZeroMallocGuard guard("complex_loadu_storeu");
            for (std::size_t off = 0; off < 17; ++off) {
                const V v = V::loadu(buf.data() + off);
                for (std::size_t k = 0; k < W; ++k) {
                    EXPECT_EQ(std::bit_cast<Bits>(v[k].real()), std::bit_cast<Bits>(buf[off + k].real()));
                    EXPECT_EQ(std::bit_cast<Bits>(v[k].imag()), std::bit_cast<Bits>(buf[off + k].imag()));
                }
                v.storeu(out.data() + off);
                for (std::size_t k = 0; k < W; ++k) {
                    EXPECT_EQ(out[off + k], buf[off + k]);
                }
            }
        }

        // Aligned loada / storea
        alignas(64) std::array<C, W> a_arr{};
        alignas(64) std::array<C, W> b_arr{};
        alignas(64) std::array<C, W> c_arr{};
        alignas(64) std::array<C, W> r_arr{};
        for (std::size_t k = 0; k < W; ++k) {
            a_arr[k] = C(static_cast<T>(k + 1) * T{0.5}, static_cast<T>(k) * T{-0.25} + T{1.0});
            b_arr[k] = C(static_cast<T>(k + 2) * T{-0.4}, static_cast<T>(k + 1) * T{0.3});
            c_arr[k] = C(static_cast<T>(k) * T{0.2} - T{1.0}, static_cast<T>(k) * T{0.6} + T{0.5});
        }

        const V va = V::loada(a_arr.data());
        const V vb = V::loada(b_arr.data());
        const V vc = V::loada(c_arr.data());

        const T tol = std::is_same_v<T, float> ? T{1e-5} : T{1e-12};

        // Helpers: real, imag, norm, mag2, conj, conj_mul, abs, arg, fma, reduce_add
        const R re_v = keisan::simd::real(va);
        const R im_v = keisan::simd::imag(va);
        const R norm_v = keisan::simd::norm(va);
        const R mag2_v = keisan::simd::mag2(va);
        const R abs_v = keisan::simd::abs(va);
        const R arg_v = keisan::simd::arg(va);
        const V conj_v = keisan::simd::conj(va);
        const V cmul_v = keisan::simd::conj_mul(va, vb);
        const V fma_v = keisan::simd::fma(va, vb, vc);
        const V add_v = va + vb;
        const V sub_v = va - vb;
        const V mul_v = va * vb;
        const V div_v = va / vb;
        const V neg_v = -va;
        const V pos_v = +va;

        for (std::size_t k = 0; k < W; ++k) {
            EXPECT_EQ(re_v[k], a_arr[k].real());
            EXPECT_EQ(im_v[k], a_arr[k].imag());
            EXPECT_NEAR(norm_v[k], std::norm(a_arr[k]), tol);
            EXPECT_EQ(norm_v[k], mag2_v[k]);
            EXPECT_NEAR(abs_v[k], std::abs(a_arr[k]), tol);
            EXPECT_NEAR(arg_v[k], std::arg(a_arr[k]), tol);
            EXPECT_EQ(conj_v[k], std::conj(a_arr[k]));

            const C exp_cmul = std::conj(a_arr[k]) * b_arr[k];
            EXPECT_NEAR(cmul_v[k].real(), exp_cmul.real(), tol);
            EXPECT_NEAR(cmul_v[k].imag(), exp_cmul.imag(), tol);

            const C exp_fma = a_arr[k] * b_arr[k] + c_arr[k];
            EXPECT_NEAR(fma_v[k].real(), exp_fma.real(), tol);
            EXPECT_NEAR(fma_v[k].imag(), exp_fma.imag(), tol);

            EXPECT_NEAR(add_v[k].real(), (a_arr[k] + b_arr[k]).real(), tol);
            EXPECT_NEAR(add_v[k].imag(), (a_arr[k] + b_arr[k]).imag(), tol);
            EXPECT_NEAR(sub_v[k].real(), (a_arr[k] - b_arr[k]).real(), tol);
            EXPECT_NEAR(sub_v[k].imag(), (a_arr[k] - b_arr[k]).imag(), tol);
            EXPECT_NEAR(mul_v[k].real(), (a_arr[k] * b_arr[k]).real(), tol);
            EXPECT_NEAR(mul_v[k].imag(), (a_arr[k] * b_arr[k]).imag(), tol);
            EXPECT_NEAR(div_v[k].real(), (a_arr[k] / b_arr[k]).real(), tol);
            EXPECT_NEAR(div_v[k].imag(), (a_arr[k] / b_arr[k]).imag(), tol);
            EXPECT_EQ(neg_v[k], -a_arr[k]);
            EXPECT_EQ(pos_v[k], a_arr[k]);
        }

        va.storea(r_arr.data());
        for (std::size_t k = 0; k < W; ++k) {
            EXPECT_EQ(r_arr[k], a_arr[k]);
        }

        // Compound ops
        V acc = va;
        acc += vb;
        acc -= vc;
        acc *= vb;
        acc /= vb;
        for (std::size_t k = 0; k < W; ++k) {
            const C expected = (((a_arr[k] + b_arr[k]) - c_arr[k]) * b_arr[k]) / b_arr[k];
            EXPECT_NEAR(acc[k].real(), expected.real(), tol * T{10});
            EXPECT_NEAR(acc[k].imag(), expected.imag(), tol * T{10});
        }

        // reduce_add
        C exp_sum(T{0}, T{0});
        for (std::size_t k = 0; k < W; ++k) exp_sum += a_arr[k];
        const C got_sum = keisan::simd::reduce_add(va);
        EXPECT_NEAR(got_sum.real(), exp_sum.real(), tol);
        EXPECT_NEAR(got_sum.imag(), exp_sum.imag(), tol);

        // Extreme magnitudes for Smith's division and hypot abs
        const T huge = []() -> T {
            if constexpr (std::is_same_v<T, float>) return 1e30f;
            else return 1e250;
        }();
        const T tiny = []() -> T {
            if constexpr (std::is_same_v<T, float>) return 1e-30f;
            else return 1e-250;
        }();
        const V vh(C(huge, huge));
        const V vt(C(tiny, tiny));
        const V qh = vh / vh;
        const V qt = vt / vt;
        const R ah = keisan::simd::abs(vh);
        const R at = keisan::simd::abs(vt);
        for (std::size_t k = 0; k < W; ++k) {
            EXPECT_NEAR(qh[k].real(), T{1}, tol);
            EXPECT_NEAR(qh[k].imag(), T{0}, tol);
            EXPECT_NEAR(qt[k].real(), T{1}, tol);
            EXPECT_NEAR(qt[k].imag(), T{0}, tol);
            EXPECT_TRUE(std::isfinite(ah[k]) && ah[k] > T{0});
            EXPECT_TRUE(std::isfinite(at[k]) && at[k] > T{0});
        }

        // Special arg() cases: all 4 quadrants, axes, signed zeros, Inf, NaN
        const T inf = std::numeric_limits<T>::infinity();
        const T qnan = std::numeric_limits<T>::quiet_NaN();
        const std::array<C, 16> arg_cases = {
            C(T{0}, T{0}),     C(T{0}, -T{0}),    C(-T{0}, T{0}),   C(-T{0}, -T{0}),
            C(T{1}, T{1}),     C(-T{1}, T{1}),    C(-T{1}, -T{1}),  C(T{1}, -T{1}),
            C(T{0}, T{2}),     C(T{0}, -T{2}),    C(T{2}, T{0}),    C(-T{2}, T{0}),
            C(inf, inf),       C(-inf, -inf),     C(qnan, T{1}),    C(T{1}, qnan),
        };
        for (std::size_t base = 0; base < arg_cases.size(); base += W) {
            std::array<C, W> chunk{};
            for (std::size_t k = 0; k < W; ++k) {
                chunk[k] = arg_cases[(base + k) % arg_cases.size()];
            }
            const R got = keisan::simd::arg(V::loadu(chunk.data()));
            for (std::size_t k = 0; k < W; ++k) {
                const T ref = std::atan2(chunk[k].imag(), chunk[k].real());
                if (std::isnan(ref)) {
                    EXPECT_TRUE(std::isnan(got[k]));
                } else {
                    EXPECT_NEAR(got[k], ref, tol);
                    if (ref == T{0}) {
                        EXPECT_EQ(std::signbit(got[k]), std::signbit(ref));
                    }
                }
            }
        }
    }

    template<typename T>
    void test_int_simd_suite() {
        using V = keisan::simd::SimdVec<T>;
        using M = keisan::simd::SimdMask<T>;
        using U = std::make_unsigned_t<T>;
        constexpr std::size_t W = V::width;
        constexpr int bits = static_cast<int>(sizeof(T) * 8);

        static_assert(keisan::simd::SimdTraits<T>::width == W);
        static_assert(V::size() == W);
        static_assert(M::width == W);

        const T t_min = std::numeric_limits<T>::min();
        const T t_max = std::numeric_limits<T>::max();
        const T u_hi = static_cast<T>(U{1} << (bits - 1));
        const T u_hi_m1 = static_cast<T>((U{1} << (bits - 1)) - U{1});

        // Build diverse boundary values covering sign bit, 0, ±1, extremes, and 32-bit half ties
        std::vector<T> vals = {
            T{0}, T{1}, t_max, t_min, u_hi, u_hi_m1,
            static_cast<T>(static_cast<U>(0x12345678ULL)),
            static_cast<T>(static_cast<U>(0xFEDCBA98ULL)),
            static_cast<T>(static_cast<U>(0x0000000100000000ULL)),
            static_cast<T>(static_cast<U>(0x00000001FFFFFFFFULL)),
            static_cast<T>(static_cast<U>(0xFFFFFFFF00000000ULL)),
            static_cast<T>(static_cast<U>(0xFFFFFFFF7FFFFFFFULL)),
            static_cast<T>(static_cast<U>(0xFFFFFFFF80000000ULL)),
            static_cast<T>(static_cast<U>(0x7FFFFFFF00000000ULL)),
            static_cast<T>(static_cast<U>(0x80000000FFFFFFFFULL)),
            static_cast<T>(static_cast<U>(0x0000000000000002ULL)),
        };
        if constexpr (std::is_signed_v<T>) {
            vals.push_back(T{-1});
            vals.push_back(T{-2});
            vals.push_back(T{-42});
            vals.push_back(T{42});
        }
        while (vals.size() < 2 * W + 16) {
            vals.push_back(static_cast<T>(static_cast<U>(vals.size() * 2654435761ULL)));
        }

        // Unaligned loadu / storeu
        alignas(64) std::vector<T> out(vals.size(), T{0});
        for (std::size_t off = 0; off + W <= vals.size(); ++off) {
            const V v = V::loadu(vals.data() + off);
            v.storeu(out.data() + off);
            for (std::size_t k = 0; k < W; ++k) {
                EXPECT_EQ(v[k], vals[off + k]);
                EXPECT_EQ(out[off + k], vals[off + k]);
            }
        }

        // Aligned loada / storea
        alignas(64) std::array<T, W> a_arr{};
        alignas(64) std::array<T, W> b_arr{};
        alignas(64) std::array<T, W> c_arr{};
        alignas(64) std::array<T, W> r_arr{};

        for (std::size_t base = 0; base + W <= vals.size(); base += W) {
            for (std::size_t k = 0; k < W; ++k) {
                a_arr[k] = vals[base + k];
                b_arr[k] = vals[(base + W - 1 - k) % vals.size()];
                c_arr[k] = vals[(base + k + 3) % vals.size()];
            }
            const V va = V::loada(a_arr.data());
            const V vb = V::loada(b_arr.data());
            const V vc = V::loada(c_arr.data());

            // Arithmetic (wrapping two's complement, zero UB)
            const V vadd = va + vb;
            const V vsub = va - vb;
            const V vmul = va * vb;
            const V vfma = keisan::simd::fma(va, vb, vc);
            const V vneg = -va;
            const V vpos = +va;
            const V vabs = keisan::simd::abs(va);
            const V vnot = ~va;
            const V vand = va & vb;
            const V vor  = va | vb;
            const V vxor = va ^ vb;

            const M eq = (va == vb);
            const M ne = (va != vb);
            const M lt = (va < vb);
            const M le = (va <= vb);
            const M gt = (va > vb);
            const M ge = (va >= vb);
            const V vsel = keisan::simd::select(lt, va, vc);
            const V vmin = keisan::simd::min(va, vb);
            const V vmax = keisan::simd::max(va, vb);

            U exp_sum = U{0};
            std::size_t exp_first_lt = W;
            for (std::size_t k = 0; k < W; ++k) {
                const T a = a_arr[k];
                const T b = b_arr[k];
                const T c = c_arr[k];
                const U ua = static_cast<U>(a);
                const U ub = static_cast<U>(b);
                const U uc = static_cast<U>(c);

                EXPECT_EQ(vadd[k], static_cast<T>(ua + ub));
                EXPECT_EQ(vsub[k], static_cast<T>(ua - ub));
                EXPECT_EQ(vmul[k], static_cast<T>(ua * ub));
                EXPECT_EQ(vfma[k], static_cast<T>(ua * ub + uc));
                EXPECT_EQ(vneg[k], static_cast<T>(U{0} - ua));
                EXPECT_EQ(vpos[k], a);
                if constexpr (std::is_signed_v<T>) {
                    EXPECT_EQ(vabs[k], a < T{0} ? static_cast<T>(U{0} - ua) : a);
                } else {
                    EXPECT_EQ(vabs[k], a);
                }
                EXPECT_EQ(vnot[k], static_cast<T>(~ua));
                EXPECT_EQ(vand[k], static_cast<T>(ua & ub));
                EXPECT_EQ(vor[k],  static_cast<T>(ua | ub));
                EXPECT_EQ(vxor[k], static_cast<T>(ua ^ ub));

                EXPECT_EQ(eq[k], a == b);
                EXPECT_EQ(ne[k], a != b);
                EXPECT_EQ(lt[k], a < b);
                EXPECT_EQ(le[k], a <= b);
                EXPECT_EQ(gt[k], a > b);
                EXPECT_EQ(ge[k], a >= b);
                EXPECT_EQ(vsel[k], (a < b) ? a : c);
                EXPECT_EQ(vmin[k], (b < a) ? b : a);
                EXPECT_EQ(vmax[k], (a < b) ? b : a);

                EXPECT_EQ((!lt)[k], !(a < b));
                EXPECT_EQ((lt && eq)[k], (a < b) && (a == b));
                EXPECT_EQ((lt || eq)[k], (a < b) || (a == b));

                if (exp_first_lt == W && (a < b)) exp_first_lt = k;
                exp_sum += ua;
            }
            EXPECT_EQ(keisan::simd::reduce_add(va), static_cast<T>(exp_sum));
            EXPECT_EQ(keisan::simd::any_of(lt), exp_first_lt != W);
            EXPECT_EQ(keisan::simd::first_true_lane(lt), exp_first_lt);

            // Shifts across edge counts
            for (int sh : {-1, 0, 1, 7, 15, 31, 32, 33, 63, 64, 65}) {
                const V sl = va << sh;
                const V sr = va >> sh;
                for (std::size_t k = 0; k < W; ++k) {
                    const U ua = static_cast<U>(a_arr[k]);
                    T exp_sl = T{0};
                    T exp_sr = T{0};
                    if (sh <= 0) {
                        exp_sl = a_arr[k];
                        exp_sr = a_arr[k];
                    } else {
                        exp_sl = (sh >= bits) ? T{0} : static_cast<T>(ua << sh);
                        if (sh >= bits) {
                            if constexpr (std::is_signed_v<T>) {
                                exp_sr = (a_arr[k] < T{0}) ? T{-1} : T{0};
                            } else {
                                exp_sr = T{0};
                            }
                        } else if constexpr (std::is_signed_v<T>) {
                            const U m = U{1} << (bits - 1 - sh);
                            exp_sr = static_cast<T>(((ua >> sh) ^ m) - m);
                        } else {
                            exp_sr = static_cast<T>(ua >> sh);
                        }
                    }
                    EXPECT_EQ(sl[k], exp_sl) << "sh=" << sh << " k=" << k;
                    EXPECT_EQ(sr[k], exp_sr) << "sh=" << sh << " k=" << k;
                }
            }

            // Compound operators
            V tmp = va;
            tmp += vb;
            tmp -= vc;
            tmp *= vb;
            tmp &= vc;
            tmp |= va;
            tmp ^= vb;
            tmp <<= 3;
            tmp >>= 2;
            tmp.storea(r_arr.data());
            for (std::size_t k = 0; k < W; ++k) {
                U x = static_cast<U>(a_arr[k]);
                x += static_cast<U>(b_arr[k]);
                x -= static_cast<U>(c_arr[k]);
                x *= static_cast<U>(b_arr[k]);
                x &= static_cast<U>(c_arr[k]);
                x |= static_cast<U>(a_arr[k]);
                x ^= static_cast<U>(b_arr[k]);
                x <<= 3;
                T xt = static_cast<T>(x);
                if constexpr (std::is_signed_v<T>) {
                    const U m = U{1} << (bits - 1 - 2);
                    xt = static_cast<T>(((x >> 2) ^ m) - m);
                } else {
                    xt = static_cast<T>(x >> 2);
                }
                EXPECT_EQ(r_arr[k], xt);
            }
        }

        // Explicit signed-overflow stress: INT_MIN negation, INT_MIN * -1, INT_MAX + 1, abs(INT_MIN)
        if constexpr (std::is_signed_v<T>) {
            const V vmin_v(t_min);
            const V vmax_v(t_max);
            const V one_v(T{1});
            const V neg1_v(T{-1});
            EXPECT_EQ((-vmin_v)[0], t_min);
            EXPECT_EQ((vmin_v * neg1_v)[0], t_min);
            EXPECT_EQ(keisan::simd::abs(vmin_v)[0], t_min);
            EXPECT_EQ((vmax_v + one_v)[0], t_min);
            EXPECT_EQ((vmin_v - one_v)[0], t_max);
            EXPECT_EQ(keisan::simd::reduce_add(vmax_v), static_cast<T>(static_cast<U>(t_max) * static_cast<U>(W)));
        }
    }

} // namespace

// ============================================================================
// Complex SIMD Tests
// ============================================================================

TEST(SimdTypesTest, ComplexFloat) {
    test_complex_simd_suite<float>();
}

TEST(SimdTypesTest, ComplexDouble) {
    test_complex_simd_suite<double>();
}

// ============================================================================
// Integer SIMD Tests
// ============================================================================

TEST(SimdTypesTest, Int32) {
    test_int_simd_suite<std::int32_t>();
}

TEST(SimdTypesTest, Uint32) {
    test_int_simd_suite<std::uint32_t>();
}

TEST(SimdTypesTest, Int64) {
    test_int_simd_suite<std::int64_t>();
}

TEST(SimdTypesTest, Uint64) {
    test_int_simd_suite<std::uint64_t>();
}

// ============================================================================
// float16_t & bfloat16_t Storage & Exact Bulk Conversion Tests
// ============================================================================

TEST(SimdTypesTest, Float16ExhaustiveRoundTrip) {
    std::vector<keisan::simd::float16_t> all_h(65536);
    std::vector<float> all_f(65536);
    std::vector<keisan::simd::float16_t> rt_h(65536);

    for (std::uint32_t b = 0; b < 65536; ++b) {
        all_h[b] = keisan::simd::float16_t::from_bits(static_cast<std::uint16_t>(b));
    }

    keisan::simd::f16_to_f32(all_h.data(), all_f.data(), all_h.size());
    keisan::simd::f32_to_f16(all_f.data(), rt_h.data(), all_f.size());

    for (std::uint32_t b = 0; b < 65536; ++b) {
        const auto h = static_cast<std::uint16_t>(b);
        const float f = all_f[b];
        const auto scalar_f = keisan::simd::float16_t::from_bits(h).to_float();
        EXPECT_EQ(std::bit_cast<std::uint32_t>(f), std::bit_cast<std::uint32_t>(scalar_f)) << "h=" << h;

        const std::uint16_t exp = static_cast<std::uint16_t>((h >> 10) & 0x1FU);
        const std::uint16_t mant = static_cast<std::uint16_t>(h & 0x03FFU);
        if (exp == 0x1FU && mant != 0U) {
            EXPECT_TRUE(std::isnan(f)) << "h=" << h;
            EXPECT_EQ((rt_h[b].to_bits() & 0x8000U), (h & 0x8000U)) << "NaN sign h=" << h;
            EXPECT_TRUE((rt_h[b].to_bits() & 0x7E00U) == 0x7E00U) << "NaN not quiet h=" << h;
        } else {
            EXPECT_EQ(rt_h[b].to_bits(), h) << "round-trip mismatch h=" << h;
        }
    }

    // Spot-check exact known IEEE binary16 values
    EXPECT_EQ(std::bit_cast<std::uint32_t>(keisan::simd::float16_t::from_bits(0x0000).to_float()), 0x00000000U); // +0
    EXPECT_EQ(std::bit_cast<std::uint32_t>(keisan::simd::float16_t::from_bits(0x8000).to_float()), 0x80000000U); // -0
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x0001).to_float(), std::ldexp(1.0f, -24));  // min subnormal
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x03FF).to_float(), 1023.0f * std::ldexp(1.0f, -24)); // max subnormal
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x0400).to_float(), std::ldexp(1.0f, -14));  // min normal
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x3C00).to_float(), 1.0f);
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x7BFF).to_float(), 65504.0f);               // max finite
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x7C00).to_float(), std::numeric_limits<float>::infinity());
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0xFC00).to_float(), -std::numeric_limits<float>::infinity());
}

TEST(SimdTypesTest, Float16RoundToNearestEvenAndEdgeCases) {
    struct Case { float in; std::uint16_t expect; };
    const std::vector<Case> cases = {
        {0.0f, 0x0000},
        {-0.0f, 0x8000},
        {std::numeric_limits<float>::denorm_min(), 0x0000},
        {-std::numeric_limits<float>::denorm_min(), 0x8000},
        {std::ldexp(1.0f, -25), 0x0000},                                  // exact tie between 0 and 2^-24 -> 0 (even)
        {-std::ldexp(1.0f, -25), 0x8000},
        {std::nextafter(std::ldexp(1.0f, -25), 1.0f), 0x0001},            // just above tie -> min subnormal
        {std::nextafter(-std::ldexp(1.0f, -25), -1.0f), 0x8001},
        {std::nextafter(std::ldexp(1.0f, -14) - std::ldexp(1.0f, -25), 0.0f), 0x03FF}, // just below tie -> max subnormal
        {std::ldexp(1.0f, -14) - std::ldexp(1.0f, -25), 0x0400},                       // exact tie (odd 0x03FF vs even 0x0400) -> min normal
        {std::ldexp(1.0f, -14) - std::ldexp(1.0f, -26), 0x0400},                       // above tie -> min normal
        {1.0f + std::ldexp(1.0f, -11), 0x3C00},                           // exact tie, even LSB -> 1.0
        {1.0f + std::ldexp(1.0f, -10) + std::ldexp(1.0f, -11), 0x3C02},   // exact tie, odd LSB -> round up
        {65504.0f, 0x7BFF},
        {std::nextafter(65520.0f, 0.0f), 0x7BFF},                         // just below overflow tie -> max finite
        {65520.0f, 0x7C00},                                               // exact overflow tie -> +Inf
        {-65520.0f, 0xFC00},                                              // exact overflow tie -> -Inf
        {std::numeric_limits<float>::infinity(), 0x7C00},
        {-std::numeric_limits<float>::infinity(), 0xFC00},
    };

    std::vector<float> in_v;
    for (const auto& c : cases) in_v.push_back(c.in);
    // Add signaling NaNs (+sNaN, -sNaN) and quiet NaNs (+qNaN, -qNaN)
    const std::uint32_t nan_bits[] = {0x7F800001U, 0xFF800001U, 0x7FC00000U, 0xFFC01234U};
    for (std::uint32_t nb : nan_bits) in_v.push_back(std::bit_cast<float>(nb));

    // Check bulk conversion against scalar across multiple sizes to exercise SIMD + tail
    for (std::size_t extra = 0; extra <= 20; ++extra) {
        std::vector<float> src = in_v;
        for (std::size_t e = 0; e < extra; ++e) src.push_back(static_cast<float>(e) * 0.125f);
        std::vector<keisan::simd::float16_t> dst(src.size());
        {
            ZeroMallocGuard guard("f32_to_f16");
            keisan::simd::f32_to_f16(src.data(), dst.data(), src.size());
        }
        for (std::size_t i = 0; i < cases.size(); ++i) {
            EXPECT_EQ(dst[i].to_bits(), cases[i].expect) << "i=" << i << " extra=" << extra;
            EXPECT_EQ(keisan::simd::float16_t(cases[i].in).to_bits(), cases[i].expect);
        }
        for (std::size_t i = cases.size(); i < in_v.size(); ++i) {
            const std::uint16_t h = dst[i].to_bits();
            const std::uint16_t hs = keisan::simd::float16_t(in_v[i]).to_bits();
            EXPECT_TRUE((h & 0x7C00U) == 0x7C00U && (h & 0x03FFU) != 0U) << "NaN became non-NaN";
            EXPECT_TRUE((h & 0x0200U) != 0U) << "NaN not quieted";
            EXPECT_EQ(h & 0x8000U, std::bit_cast<std::uint32_t>(in_v[i]) >> 16 & 0x8000U);
            EXPECT_EQ(h, hs);
        }
    }
}

TEST(SimdTypesTest, BFloat16ExhaustiveRoundTripAndRNE) {
    std::vector<keisan::simd::bfloat16_t> all_b(65536);
    std::vector<float> all_f(65536);
    std::vector<keisan::simd::bfloat16_t> rt_b(65536);

    for (std::uint32_t b = 0; b < 65536; ++b) {
        all_b[b] = keisan::simd::bfloat16_t::from_bits(static_cast<std::uint16_t>(b));
    }

    keisan::simd::bf16_to_f32(all_b.data(), all_f.data(), all_b.size());
    keisan::simd::f32_to_bf16(all_f.data(), rt_b.data(), all_f.size());

    for (std::uint32_t b = 0; b < 65536; ++b) {
        const auto raw = static_cast<std::uint16_t>(b);
        const std::uint32_t expected_u32 = static_cast<std::uint32_t>(raw) << 16;
        EXPECT_EQ(std::bit_cast<std::uint32_t>(all_f[b]), expected_u32) << "b=" << b;
        if ((expected_u32 & 0x7FFFFFFFU) > 0x7F800000U) {
            EXPECT_TRUE(std::isnan(all_f[b]));
            EXPECT_EQ(rt_b[b].to_bits() & 0x8000U, raw & 0x8000U);
            EXPECT_TRUE((rt_b[b].to_bits() & 0x0040U) != 0U);
        } else {
            EXPECT_EQ(rt_b[b].to_bits(), raw) << "b=" << b;
        }
    }

    struct RawCase { std::uint32_t in_u32; std::uint16_t expect; };
    const std::vector<RawCase> rne_cases = {
        {0x00000000U, 0x0000}, // +0
        {0x80000000U, 0x8000}, // -0
        {0x00007FFFU, 0x0000}, // subnormal below tie
        {0x00008000U, 0x0000}, // subnormal exact tie -> even 0
        {0x00008001U, 0x0001}, // subnormal just above tie -> min bf16 subnormal
        {0x00018000U, 0x0002}, // subnormal exact tie -> even 2
        {0x3F808000U, 0x3F80}, // exact tie, even LSB -> 1.0
        {0x3F818000U, 0x3F82}, // exact tie, odd LSB -> round up
        {0x3F808001U, 0x3F81}, // just above tie -> round up
        {0x7F7FFFFFU, 0x7F80}, // max finite f32 overflows to +Inf
        {0xFF7FFFFFU, 0xFF80}, // min finite f32 overflows to -Inf
        {0x7F800000U, 0x7F80}, // +Inf
        {0xFF800000U, 0xFF80}, // -Inf
        {0x7F800001U, 0x7FC0}, // +sNaN -> +qNaN
        {0xFF800001U, 0xFFC0}, // -sNaN -> -qNaN
    };

    for (std::size_t extra = 0; extra <= 20; ++extra) {
        std::vector<float> src;
        for (const auto& c : rne_cases) src.push_back(std::bit_cast<float>(c.in_u32));
        for (std::size_t e = 0; e < extra; ++e) src.push_back(static_cast<float>(e) + 0.5f);
        std::vector<keisan::simd::bfloat16_t> dst(src.size());
        {
            ZeroMallocGuard guard("f32_to_bf16");
            keisan::simd::f32_to_bf16(src.data(), dst.data(), src.size());
        }
        for (std::size_t i = 0; i < rne_cases.size(); ++i) {
            EXPECT_EQ(dst[i].to_bits(), rne_cases[i].expect) << "i=" << i << " extra=" << extra;
            EXPECT_EQ(keisan::simd::bfloat16_t(src[i]).to_bits(), rne_cases[i].expect);
        }
    }
}

TEST(SimdTypesTest, HalfSpanOverloads) {
    std::array<float, 19> src{};
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i) * 0.5f - 4.0f;

    std::array<keisan::simd::float16_t, 19> f16{};
    std::array<float, 19> f16_rt{};
    keisan::simd::f32_to_f16(std::span<const float>(src), std::span<keisan::simd::float16_t>(f16));
    keisan::simd::f16_to_f32(std::span<const keisan::simd::float16_t>(f16), std::span<float>(f16_rt));
    for (std::size_t i = 0; i < src.size(); ++i) EXPECT_EQ(f16_rt[i], src[i]);

    std::array<keisan::simd::bfloat16_t, 19> bf16{};
    std::array<float, 19> bf16_rt{};
    keisan::simd::f32_to_bf16(std::span<const float>(src), std::span<keisan::simd::bfloat16_t>(bf16));
    keisan::simd::bf16_to_f32(std::span<const keisan::simd::bfloat16_t>(bf16), std::span<float>(bf16_rt));
    for (std::size_t i = 0; i < src.size(); ++i) EXPECT_EQ(bf16_rt[i], src[i]);

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    std::array<keisan::simd::float16_t, 5> bad_f16{};
    std::array<keisan::simd::bfloat16_t, 5> bad_bf16{};
    EXPECT_THROW(keisan::simd::f32_to_f16(std::span<const float>(src), std::span<keisan::simd::float16_t>(bad_f16)), std::invalid_argument);
    EXPECT_THROW(keisan::simd::f32_to_bf16(std::span<const float>(src), std::span<keisan::simd::bfloat16_t>(bad_bf16)), std::invalid_argument);
#endif
}
