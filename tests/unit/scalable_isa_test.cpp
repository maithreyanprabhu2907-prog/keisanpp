#include <keisan/ksimd.hpp>
#include <keisan/simd/integers.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <vector>

namespace scalable_test {

    inline int check_true(bool cond, const char* msg, std::size_t n = 0, std::size_t idx = 0) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s (n=%zu idx=%zu)\n", msg, n, idx);
            return 1;
        }
        return 0;
    }

    template<typename T>
    inline bool fp_equal_or_close(T got, T exp, T tol = T{0}) {
        if constexpr (std::is_floating_point_v<T>) {
            if (std::isnan(exp)) return std::isnan(got);
            if (std::isinf(exp)) return std::isinf(got) && std::signbit(got) == std::signbit(exp);
            if (tol == T{0}) {
                if (exp == T{0}) return got == T{0};
                return got == exp;
            }
            return std::fabs(got - exp) <= tol * std::max(T{1}, std::fabs(exp));
        } else {
            return got == exp;
        }
    }

    template<typename T>
    inline bool fp_bitwise_eq(T a, T b) {
        if constexpr (std::is_same_v<T, float>) {
            return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
        } else if constexpr (std::is_same_v<T, double>) {
            return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
        } else {
            return a == b;
        }
    }

    template<typename T>
    inline T make_canary() {
        if constexpr (std::is_floating_point_v<T>) {
            return std::bit_cast<T>(sizeof(T) == 4 ? std::uint32_t{0x7FC12345U} : std::uint64_t{0x7FF8123456789ABCULL});
        } else {
            return static_cast<T>(static_cast<std::make_unsigned_t<T>>(0xDEADBEEFCAFEBABEULL));
        }
    }

    template<typename T>
    inline int check_guard(const std::vector<T>& buf, std::size_t kGuard, std::size_t n, const char* label) {
        const T canary = make_canary<T>();
        for (std::size_t g = 0; g < kGuard; ++g) {
            if (!fp_bitwise_eq(buf[g], canary)) {
                return check_true(false, label, n, g);
            }
            if (!fp_bitwise_eq(buf[kGuard + n + g], canary)) {
                return check_true(false, label, n, kGuard + n + g);
            }
        }
        return 0;
    }

    template<typename T>
    inline int test_simd_vec_fp() {
        using V = keisan::simd::SimdVec<T>;
        using M = keisan::simd::SimdMask<T>;
        constexpr std::size_t W = V::width;
        const T tol = std::is_same_v<T, float> ? T{1e-5} : T{1e-12};
        int fails = 0;

        std::array<T, W> a{};
        std::array<T, W> b{};
        std::array<T, W> c{};
        std::array<T, W> out{};
        for (std::size_t k = 0; k < W; ++k) {
            a[k] = static_cast<T>(k) * T{1.25} - T{3.0};
            b[k] = static_cast<T>(k + 1) * T{0.75} + T{0.5};
            c[k] = static_cast<T>(k) * T{-0.5} + T{2.0};
        }

        const V va = V::loadu(a.data());
        const V vb = V::loadu(b.data());
        const V vc = V::loadu(c.data());
        const V vadd = va + vb;
        const V vsub = va - vb;
        const V vmul = va * vb;
        const V vdiv = va / vb;
        const V vneg = -va;
        const V vabs = keisan::simd::abs(va);
        const V vfma = keisan::simd::fma(va, vb, vc);
        const V vsqrt = keisan::simd::sqrt(vabs);
        const V vmin = keisan::simd::min(va, vb);
        const V vmax = keisan::simd::max(va, vb);
        const M lt = va < vb;
        const M le = va <= vb;
        const M gt = va > vb;
        const M ge = va >= vb;
        const M eq = va == vb;
        const M ne = va != vb;
        const V vsel = keisan::simd::select(lt, va, vc);

        T exp_sum = T{0};
        T exp_min = a[0];
        T exp_max = a[0];
        std::size_t exp_first = W;
        for (std::size_t k = 0; k < W; ++k) {
            fails += check_true(fp_equal_or_close(vadd[k], a[k] + b[k], tol), "fp add", W, k);
            fails += check_true(fp_equal_or_close(vsub[k], a[k] - b[k], tol), "fp sub", W, k);
            fails += check_true(fp_equal_or_close(vmul[k], a[k] * b[k], tol), "fp mul", W, k);
            fails += check_true(fp_equal_or_close(vdiv[k], a[k] / b[k], tol), "fp div", W, k);
            fails += check_true(fp_equal_or_close(vneg[k], -a[k]), "fp neg", W, k);
            fails += check_true(fp_equal_or_close(vabs[k], std::fabs(a[k])), "fp abs", W, k);
            fails += check_true(fp_equal_or_close(vfma[k], std::fma(a[k], b[k], c[k]), tol), "fp fma", W, k);
            fails += check_true(fp_equal_or_close(vsqrt[k], std::sqrt(std::fabs(a[k])), tol), "fp sqrt", W, k);
            fails += check_true(fp_equal_or_close(vmin[k], (b[k] < a[k]) ? b[k] : a[k]), "fp min", W, k);
            fails += check_true(fp_equal_or_close(vmax[k], (a[k] < b[k]) ? b[k] : a[k]), "fp max", W, k);
            fails += check_true(lt[k] == (a[k] < b[k]), "fp lt", W, k);
            fails += check_true(le[k] == (a[k] <= b[k]), "fp le", W, k);
            fails += check_true(gt[k] == (a[k] > b[k]), "fp gt", W, k);
            fails += check_true(ge[k] == (a[k] >= b[k]), "fp ge", W, k);
            fails += check_true(eq[k] == (a[k] == b[k]), "fp eq", W, k);
            fails += check_true(ne[k] == (a[k] != b[k]), "fp ne", W, k);
            fails += check_true(fp_equal_or_close(vsel[k], (a[k] < b[k]) ? a[k] : c[k]), "fp select", W, k);
            exp_sum += a[k];
            if (a[k] < exp_min) exp_min = a[k];
            if (a[k] > exp_max) exp_max = a[k];
            if (exp_first == W && (a[k] < b[k])) exp_first = k;
        }
        fails += check_true(fp_equal_or_close(keisan::simd::reduce_add(va), exp_sum, tol), "fp reduce_add", W, 0);
        fails += check_true(fp_equal_or_close(keisan::simd::reduce_min(va), exp_min), "fp reduce_min", W, 0);
        fails += check_true(fp_equal_or_close(keisan::simd::reduce_max(va), exp_max), "fp reduce_max", W, 0);
        fails += check_true(keisan::simd::any_of(lt) == (exp_first != W), "fp any_of", W, 0);
        fails += check_true(keisan::simd::first_true_lane(lt) == exp_first, "fp first_true_lane", W, 0);
        fails += check_true(!keisan::simd::any_of(M(false)), "fp any_of false", W, 0);
        fails += check_true(keisan::simd::first_true_lane(M(false)) == W, "fp first_true_lane none", W, 0);
        fails += check_true(keisan::simd::first_true_lane(va > vb) == [&]() {
            for (std::size_t k = 0; k < W; ++k) if (a[k] > b[k]) return k;
            return W;
        }(), "fp first_true_lane gt", W, 0);

        va.storeu(out.data());
        for (std::size_t k = 0; k < W; ++k) {
            fails += check_true(out[k] == a[k], "fp storeu", W, k);
        }

        // NaN semantics for min/max vs reduce_min/reduce_max
        const T qnan = std::numeric_limits<T>::quiet_NaN();
        const V v_nan(qnan);
        const V v_one(T{1});
        fails += check_true(std::isnan(keisan::simd::min(v_nan, v_one)[0]), "fp min(NaN,1) == NaN", W, 0);
        fails += check_true(keisan::simd::min(v_one, v_nan)[0] == T{1}, "fp min(1,NaN) == 1", W, 0);
        fails += check_true(std::isnan(keisan::simd::max(v_nan, v_one)[0]), "fp max(NaN,1) == NaN", W, 0);
        fails += check_true(keisan::simd::max(v_one, v_nan)[0] == T{1}, "fp max(1,NaN) == 1", W, 0);
        fails += check_true(std::isnan(keisan::simd::reduce_min(v_nan)), "fp reduce_min all NaN", W, 0);
        fails += check_true(std::isnan(keisan::simd::reduce_max(v_nan)), "fp reduce_max all NaN", W, 0);

        // Masked load/store on SVE/RVV fixed-VL backends
#if (defined(KEISAN_HAS_SVE) || defined(KEISAN_HAS_RVV)) && !defined(KEISAN_HAS_STD_SIMD)
        constexpr std::size_t kGuard = 8;
        for (std::size_t tail = 0; tail <= W; ++tail) {
            std::vector<T> dst(2 * kGuard + tail, make_canary<T>());
            const V masked_v = V::load_masked(a.data(), tail);
            masked_v.store_masked(dst.data() + kGuard, tail);
            fails += check_guard(dst, kGuard, tail, "fp store_masked guard");
            for (std::size_t k = 0; k < tail; ++k) {
                fails += check_true(dst[kGuard + k] == a[k], "fp store_masked value", tail, k);
            }
        }
#endif
        return fails;
    }

    template<typename T>
    inline int test_simd_vec_int() {
        using V = keisan::simd::SimdVec<T>;
        using M = keisan::simd::SimdMask<T>;
        using U = std::make_unsigned_t<T>;
        constexpr std::size_t W = V::width;
        int fails = 0;

        std::array<T, W> a{};
        std::array<T, W> b{};
        std::array<T, W> c{};
        for (std::size_t k = 0; k < W; ++k) {
            if constexpr (std::is_signed_v<T>) {
                a[k] = (k == 0) ? std::numeric_limits<T>::min() : static_cast<T>(static_cast<int>(k) * 7 - 15);
                b[k] = (k == 0) ? T{-1} : static_cast<T>(static_cast<int>(k) * 3 - 5);
            } else {
                a[k] = (k == 0) ? std::numeric_limits<T>::max() : static_cast<T>(static_cast<U>(k) * 11U + 3U);
                b[k] = static_cast<T>(static_cast<U>(k) * 5U + 1U);
            }
            c[k] = static_cast<T>(static_cast<U>(k) + 2U);
        }

        const V va = V::loadu(a.data());
        const V vb = V::loadu(b.data());
        const V vc = V::loadu(c.data());
        const V vadd = va + vb;
        const V vsub = va - vb;
        const V vmul = va * vb;
        const V vfma = keisan::simd::fma(va, vb, vc);
        const V vneg = -va;
        const V vabs = keisan::simd::abs(va);
        const V vmin = keisan::simd::min(va, vb);
        const V vmax = keisan::simd::max(va, vb);
        const M lt = va < vb;
        const V vsel = keisan::simd::select(lt, va, vc);

        U exp_sum{0};
        T exp_min = a[0];
        T exp_max = a[0];
        std::size_t exp_first = W;
        for (std::size_t k = 0; k < W; ++k) {
            const U ua = static_cast<U>(a[k]);
            const U ub = static_cast<U>(b[k]);
            const U uc = static_cast<U>(c[k]);
            fails += check_true(vadd[k] == static_cast<T>(ua + ub), "int add", W, k);
            fails += check_true(vsub[k] == static_cast<T>(ua - ub), "int sub", W, k);
            fails += check_true(vmul[k] == static_cast<T>(ua * ub), "int mul", W, k);
            fails += check_true(vfma[k] == static_cast<T>(ua * ub + uc), "int fma", W, k);
            fails += check_true(vneg[k] == static_cast<T>(U{0} - ua), "int neg", W, k);
            if constexpr (std::is_signed_v<T>) {
                fails += check_true(vabs[k] == (a[k] < T{0} ? static_cast<T>(U{0} - ua) : a[k]), "int abs", W, k);
            } else {
                fails += check_true(vabs[k] == a[k], "uint abs", W, k);
            }
            fails += check_true(vmin[k] == (b[k] < a[k] ? b[k] : a[k]), "int min", W, k);
            fails += check_true(vmax[k] == (a[k] < b[k] ? b[k] : a[k]), "int max", W, k);
            fails += check_true(lt[k] == (a[k] < b[k]), "int lt", W, k);
            fails += check_true(vsel[k] == (a[k] < b[k] ? a[k] : c[k]), "int select", W, k);
            exp_sum += ua;
            if (a[k] < exp_min) exp_min = a[k];
            if (a[k] > exp_max) exp_max = a[k];
            if (exp_first == W && (a[k] < b[k])) exp_first = k;
        }
        fails += check_true(keisan::simd::reduce_add(va) == static_cast<T>(exp_sum), "int reduce_add", W, 0);
        fails += check_true(keisan::simd::reduce_min(va) == exp_min, "int reduce_min", W, 0);
        fails += check_true(keisan::simd::reduce_max(va) == exp_max, "int reduce_max", W, 0);
        fails += check_true(keisan::simd::any_of(lt) == (exp_first != W), "int any_of", W, 0);
        fails += check_true(keisan::simd::first_true_lane(lt) == exp_first, "int first_true_lane", W, 0);

        // Shift edge cases
        constexpr int bits = static_cast<int>(sizeof(T) * 8);
        const V sl_big = va << bits;
        const V sr_big = va >> bits;
        for (std::size_t k = 0; k < W; ++k) {
            fails += check_true(sl_big[k] == T{0}, "int shl >= bits", W, k);
            if constexpr (std::is_signed_v<T>) {
                fails += check_true(sr_big[k] == (a[k] < T{0} ? T{-1} : T{0}), "int shr >= bits", W, k);
            } else {
                fails += check_true(sr_big[k] == T{0}, "uint shr >= bits", W, k);
            }
        }
        return fails;
    }

    inline int test_simd_vec_all() {
        int fails = 0;
        fails += test_simd_vec_fp<float>();
        fails += test_simd_vec_fp<double>();
        fails += test_simd_vec_int<std::int32_t>();
        fails += test_simd_vec_int<std::uint32_t>();
        fails += test_simd_vec_int<std::int64_t>();
        fails += test_simd_vec_int<std::uint64_t>();
        return fails;
    }

    template<typename VlaNsTag, typename T>
    inline int run_vla_suite_for_type(const char* name) {
        constexpr std::size_t kGuard = 16;
        constexpr std::array<std::size_t, 18> kSizes = {
            0, 1, 2, 3, 4, 5, 7, 8, 9, 13, 15, 16, 17, 31, 32, 33, 65, 129
        };
        const T canary = make_canary<T>();
        const T tol = std::is_same_v<T, float> ? T{1e-5} : (std::is_same_v<T, double> ? T{1e-12} : T{0});
        int fails = 0;

        for (std::size_t n : kSizes) {
            std::vector<T> a(2 * kGuard + n, canary);
            std::vector<T> b(2 * kGuard + n, canary);
            std::vector<T> c(2 * kGuard + n, canary);
            std::vector<T> out(2 * kGuard + n, canary);
            for (std::size_t i = 0; i < n; ++i) {
                if constexpr (std::is_floating_point_v<T>) {
                    a[kGuard + i] = static_cast<T>(static_cast<int>(i % 19) - 9) * T{0.75};
                    b[kGuard + i] = static_cast<T>((i % 11) + 1) * T{0.5};
                    c[kGuard + i] = static_cast<T>(static_cast<int>(i % 13) - 6) * T{0.25};
                } else if constexpr (std::is_signed_v<T>) {
                    a[kGuard + i] = (i == 0) ? std::numeric_limits<T>::min() : static_cast<T>(static_cast<int>(i % 23) - 11);
                    b[kGuard + i] = (i == 0) ? T{-1} : static_cast<T>(static_cast<int>(i % 17) - 8);
                    c[kGuard + i] = static_cast<T>(static_cast<int>(i % 7) - 3);
                } else {
                    using U = std::make_unsigned_t<T>;
                    a[kGuard + i] = (i == 0) ? std::numeric_limits<T>::max() : static_cast<T>(static_cast<U>(i) * 13U + 1U);
                    b[kGuard + i] = static_cast<T>(static_cast<U>(i) * 7U + 2U);
                    c[kGuard + i] = static_cast<T>(static_cast<U>(i) * 3U + 5U);
                }
            }

            const T* pa = a.data() + kGuard;
            const T* pb = b.data() + kGuard;
            const T* pc = c.data() + kGuard;
            T* po = out.data() + kGuard;

            auto reset_out = [&]() {
                std::fill(out.begin(), out.end(), canary);
            };

            reset_out();
            VlaNsTag::array_add(pa, pb, po, n);
            fails += check_guard(out, kGuard, n, name);
            for (std::size_t i = 0; i < n; ++i) {
                T exp{};
                if constexpr (std::is_integral_v<T>) {
                    using U = std::make_unsigned_t<T>;
                    exp = static_cast<T>(static_cast<U>(pa[i]) + static_cast<U>(pb[i]));
                } else {
                    exp = pa[i] + pb[i];
                }
                fails += check_true(fp_equal_or_close(po[i], exp, tol), "vla add", n, i);
            }

            reset_out();
            VlaNsTag::array_sub(pa, pb, po, n);
            fails += check_guard(out, kGuard, n, name);
            for (std::size_t i = 0; i < n; ++i) {
                T exp{};
                if constexpr (std::is_integral_v<T>) {
                    using U = std::make_unsigned_t<T>;
                    exp = static_cast<T>(static_cast<U>(pa[i]) - static_cast<U>(pb[i]));
                } else {
                    exp = pa[i] - pb[i];
                }
                fails += check_true(fp_equal_or_close(po[i], exp, tol), "vla sub", n, i);
            }

            reset_out();
            VlaNsTag::array_mul(pa, pb, po, n);
            fails += check_guard(out, kGuard, n, name);
            for (std::size_t i = 0; i < n; ++i) {
                T exp{};
                if constexpr (std::is_integral_v<T>) {
                    using U = std::make_unsigned_t<T>;
                    exp = static_cast<T>(static_cast<U>(pa[i]) * static_cast<U>(pb[i]));
                } else {
                    exp = pa[i] * pb[i];
                }
                fails += check_true(fp_equal_or_close(po[i], exp, tol), "vla mul", n, i);
            }

            reset_out();
            VlaNsTag::array_fma(pa, pb, pc, po, n);
            fails += check_guard(out, kGuard, n, name);
            for (std::size_t i = 0; i < n; ++i) {
                T exp{};
                if constexpr (std::is_integral_v<T>) {
                    using U = std::make_unsigned_t<T>;
                    exp = static_cast<T>(static_cast<U>(pa[i]) * static_cast<U>(pb[i]) + static_cast<U>(pc[i]));
                } else {
                    exp = std::fma(pa[i], pb[i], pc[i]);
                }
                fails += check_true(fp_equal_or_close(po[i], exp, tol), "vla fma", n, i);
            }

            reset_out();
            VlaNsTag::array_abs(pa, po, n);
            fails += check_guard(out, kGuard, n, name);
            for (std::size_t i = 0; i < n; ++i) {
                T exp{};
                if constexpr (std::is_floating_point_v<T>) {
                    exp = std::fabs(pa[i]);
                } else if constexpr (std::is_signed_v<T>) {
                    using U = std::make_unsigned_t<T>;
                    exp = pa[i] < T{0} ? static_cast<T>(U{0} - static_cast<U>(pa[i])) : pa[i];
                } else {
                    exp = pa[i];
                }
                fails += check_true(fp_equal_or_close(po[i], exp), "vla abs", n, i);
            }

            if constexpr (std::is_floating_point_v<T>) {
                reset_out();
                VlaNsTag::array_div(pa, pb, po, n);
                fails += check_guard(out, kGuard, n, name);
                for (std::size_t i = 0; i < n; ++i) {
                    fails += check_true(fp_equal_or_close(po[i], pa[i] / pb[i], tol), "vla div", n, i);
                }

                reset_out();
                VlaNsTag::array_sqrt(pb, po, n);
                fails += check_guard(out, kGuard, n, name);
                for (std::size_t i = 0; i < n; ++i) {
                    fails += check_true(fp_equal_or_close(po[i], std::sqrt(pb[i]), tol), "vla sqrt", n, i);
                }
            }

            reset_out();
            VlaNsTag::array_min(pa, pb, po, n);
            fails += check_guard(out, kGuard, n, name);
            for (std::size_t i = 0; i < n; ++i) {
                fails += check_true(fp_equal_or_close(po[i], (pb[i] < pa[i]) ? pb[i] : pa[i]), "vla min", n, i);
            }

            reset_out();
            VlaNsTag::array_max(pa, pb, po, n);
            fails += check_guard(out, kGuard, n, name);
            for (std::size_t i = 0; i < n; ++i) {
                fails += check_true(fp_equal_or_close(po[i], (pa[i] < pb[i]) ? pb[i] : pa[i]), "vla max", n, i);
            }

            reset_out();
            VlaNsTag::array_select_lt(pa, pb, pa, pc, po, n);
            fails += check_guard(out, kGuard, n, name);
            for (std::size_t i = 0; i < n; ++i) {
                fails += check_true(fp_equal_or_close(po[i], (pa[i] < pb[i]) ? pa[i] : pc[i]), "vla select_lt", n, i);
            }

            const T got_sum = VlaNsTag::array_reduce_add(pa, n);
            const T got_min = VlaNsTag::array_reduce_min(pa, n);
            const T got_max = VlaNsTag::array_reduce_max(pa, n);
            if (n == 0) {
                fails += check_true(got_sum == T{0}, "vla reduce_add empty", n, 0);
                if constexpr (std::is_floating_point_v<T>) {
                    fails += check_true(std::isnan(got_min), "vla reduce_min empty", n, 0);
                    fails += check_true(std::isnan(got_max), "vla reduce_max empty", n, 0);
                } else {
                    fails += check_true(got_min == std::numeric_limits<T>::max(), "vla reduce_min empty", n, 0);
                    fails += check_true(got_max == std::numeric_limits<T>::min(), "vla reduce_max empty", n, 0);
                }
            } else {
                T exp_min = pa[0];
                T exp_max = pa[0];
                if constexpr (std::is_integral_v<T>) {
                    using U = std::make_unsigned_t<T>;
                    U exp_sum{0};
                    for (std::size_t i = 0; i < n; ++i) {
                        exp_sum += static_cast<U>(pa[i]);
                        if (pa[i] < exp_min) exp_min = pa[i];
                        if (pa[i] > exp_max) exp_max = pa[i];
                    }
                    fails += check_true(got_sum == static_cast<T>(exp_sum), "vla reduce_add int", n, 0);
                } else {
                    T exp_sum{0};
                    for (std::size_t i = 0; i < n; ++i) {
                        exp_sum += pa[i];
                        if (pa[i] < exp_min) exp_min = pa[i];
                        if (pa[i] > exp_max) exp_max = pa[i];
                    }
                    fails += check_true(fp_equal_or_close(got_sum, exp_sum, tol * T{8}), "vla reduce_add fp", n, 0);
                }
                fails += check_true(fp_equal_or_close(got_min, exp_min), "vla reduce_min", n, 0);
                fails += check_true(fp_equal_or_close(got_max, exp_max), "vla reduce_max", n, 0);
            }

            const T threshold = T{2};
            std::size_t exp_hit = n;
            for (std::size_t i = 0; i < n; ++i) {
                if (pa[i] > threshold) {
                    exp_hit = i;
                    break;
                }
            }
            const std::size_t got_hit = VlaNsTag::array_find_first_gt(pa, threshold, n);
            fails += check_true(got_hit == exp_hit, "vla find_first_gt", n, got_hit);
        }

        // All-NaN reduction check for FP types
        if constexpr (std::is_floating_point_v<T>) {
            const std::vector<T> all_nan(11, std::numeric_limits<T>::quiet_NaN());
            fails += check_true(std::isnan(VlaNsTag::array_reduce_min(all_nan.data(), all_nan.size())), "vla reduce_min all NaN", 11, 0);
            fails += check_true(std::isnan(VlaNsTag::array_reduce_max(all_nan.data(), all_nan.size())), "vla reduce_max all NaN", 11, 0);
        }
        return fails;
    }

#if defined(KEISAN_HAS_SVE_VLA)
    struct SveVlaTag {
        template<typename T> static void array_add(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::sve_vla::array_add(a, b, o, n); }
        template<typename T> static void array_sub(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::sve_vla::array_sub(a, b, o, n); }
        template<typename T> static void array_mul(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::sve_vla::array_mul(a, b, o, n); }
        template<typename T> static void array_div(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::sve_vla::array_div(a, b, o, n); }
        template<typename T> static void array_fma(const T* a, const T* b, const T* c, T* o, std::size_t n) { keisan::simd::sve_vla::array_fma(a, b, c, o, n); }
        template<typename T> static void array_abs(const T* a, T* o, std::size_t n) { keisan::simd::sve_vla::array_abs(a, o, n); }
        template<typename T> static void array_sqrt(const T* a, T* o, std::size_t n) { keisan::simd::sve_vla::array_sqrt(a, o, n); }
        template<typename T> static void array_min(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::sve_vla::array_min(a, b, o, n); }
        template<typename T> static void array_max(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::sve_vla::array_max(a, b, o, n); }
        template<typename T> static void array_select_lt(const T* a, const T* b, const T* t, const T* f, T* o, std::size_t n) { keisan::simd::sve_vla::array_select_lt(a, b, t, f, o, n); }
        template<typename T> static T array_reduce_add(const T* s, std::size_t n) { return keisan::simd::sve_vla::array_reduce_add(s, n); }
        template<typename T> static T array_reduce_min(const T* s, std::size_t n) { return keisan::simd::sve_vla::array_reduce_min(s, n); }
        template<typename T> static T array_reduce_max(const T* s, std::size_t n) { return keisan::simd::sve_vla::array_reduce_max(s, n); }
        template<typename T> static std::size_t array_find_first_gt(const T* s, T thr, std::size_t n) { return keisan::simd::sve_vla::array_find_first_gt(s, thr, n); }
    };
#endif

#if defined(KEISAN_HAS_RVV_VLA)
    struct RvvVlaTag {
        template<typename T> static void array_add(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::rvv_vla::array_add(a, b, o, n); }
        template<typename T> static void array_sub(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::rvv_vla::array_sub(a, b, o, n); }
        template<typename T> static void array_mul(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::rvv_vla::array_mul(a, b, o, n); }
        template<typename T> static void array_div(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::rvv_vla::array_div(a, b, o, n); }
        template<typename T> static void array_fma(const T* a, const T* b, const T* c, T* o, std::size_t n) { keisan::simd::rvv_vla::array_fma(a, b, c, o, n); }
        template<typename T> static void array_abs(const T* a, T* o, std::size_t n) { keisan::simd::rvv_vla::array_abs(a, o, n); }
        template<typename T> static void array_sqrt(const T* a, T* o, std::size_t n) { keisan::simd::rvv_vla::array_sqrt(a, o, n); }
        template<typename T> static void array_min(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::rvv_vla::array_min(a, b, o, n); }
        template<typename T> static void array_max(const T* a, const T* b, T* o, std::size_t n) { keisan::simd::rvv_vla::array_max(a, b, o, n); }
        template<typename T> static void array_select_lt(const T* a, const T* b, const T* t, const T* f, T* o, std::size_t n) { keisan::simd::rvv_vla::array_select_lt(a, b, t, f, o, n); }
        template<typename T> static T array_reduce_add(const T* s, std::size_t n) { return keisan::simd::rvv_vla::array_reduce_add(s, n); }
        template<typename T> static T array_reduce_min(const T* s, std::size_t n) { return keisan::simd::rvv_vla::array_reduce_min(s, n); }
        template<typename T> static T array_reduce_max(const T* s, std::size_t n) { return keisan::simd::rvv_vla::array_reduce_max(s, n); }
        template<typename T> static std::size_t array_find_first_gt(const T* s, T thr, std::size_t n) { return keisan::simd::rvv_vla::array_find_first_gt(s, thr, n); }
    };
#endif

    inline int test_sve_vla() {
#if defined(KEISAN_HAS_SVE_VLA)
        std::printf("SVE VLA runtime width: f32=%zu f64=%zu\n",
                    keisan::simd::sve_vla::runtime_width<float>(),
                    keisan::simd::sve_vla::runtime_width<double>());
        int fails = 0;
        fails += run_vla_suite_for_type<SveVlaTag, float>("sve_vla f32 guard");
        fails += run_vla_suite_for_type<SveVlaTag, double>("sve_vla f64 guard");
        fails += run_vla_suite_for_type<SveVlaTag, std::int32_t>("sve_vla i32 guard");
        fails += run_vla_suite_for_type<SveVlaTag, std::uint32_t>("sve_vla u32 guard");
        fails += run_vla_suite_for_type<SveVlaTag, std::int64_t>("sve_vla i64 guard");
        fails += run_vla_suite_for_type<SveVlaTag, std::uint64_t>("sve_vla u64 guard");
        return fails;
#else
        return 0;
#endif
    }

    inline int test_rvv_vla() {
#if defined(KEISAN_HAS_RVV_VLA)
        std::printf("RVV VLA runtime width: f32=%zu f64=%zu\n",
                    keisan::simd::rvv_vla::runtime_width<float>(),
                    keisan::simd::rvv_vla::runtime_width<double>());
        int fails = 0;
        fails += run_vla_suite_for_type<RvvVlaTag, float>("rvv_vla f32 guard");
        fails += run_vla_suite_for_type<RvvVlaTag, double>("rvv_vla f64 guard");
        fails += run_vla_suite_for_type<RvvVlaTag, std::int32_t>("rvv_vla i32 guard");
        fails += run_vla_suite_for_type<RvvVlaTag, std::uint32_t>("rvv_vla u32 guard");
        fails += run_vla_suite_for_type<RvvVlaTag, std::int64_t>("rvv_vla i64 guard");
        fails += run_vla_suite_for_type<RvvVlaTag, std::uint64_t>("rvv_vla u64 guard");
        return fails;
#else
        return 0;
#endif
    }

} // namespace scalable_test

#if defined(KEISAN_SCALABLE_ISA_STANDALONE)
int main() {
    int fails = 0;
    fails += scalable_test::test_simd_vec_all();
    fails += scalable_test::test_sve_vla();
    fails += scalable_test::test_rvv_vla();
    if (fails == 0) {
        std::printf("PASS: scalable_isa_test\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: scalable_isa_test (%d failures)\n", fails);
    return 1;
}
#else
#include <gtest/gtest.h>

TEST(ScalableIsaTest, SimdBackendOpsAndOddTails) {
    EXPECT_EQ(scalable_test::test_simd_vec_all(), 0);
}

TEST(ScalableIsaTest, SveVlaRuntimeWidthsAndSentinels) {
    EXPECT_EQ(scalable_test::test_sve_vla(), 0);
}

TEST(ScalableIsaTest, RvvVlaRuntimeWidthsAndSentinels) {
    EXPECT_EQ(scalable_test::test_rvv_vla(), 0);
}
#endif
