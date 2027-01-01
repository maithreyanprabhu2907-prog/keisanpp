#include <gtest/gtest.h>

#include <keisan/dispatch.hpp>
#include <keisan/kreduce.hpp>
#include <keisan/matrix_free/dg_sumfact.hpp>
#include <keisan/sparse/spmv.hpp>
#include <keisan/tensor/matvec.hpp>

#include "../support/zero_malloc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

    using keisan::dispatch::IsaTier;

    constexpr std::array<IsaTier, 5> kAllTiers = {
        IsaTier::scalar,
        IsaTier::sse2,
        IsaTier::avx2,
        IsaTier::avx512,
        IsaTier::neon
    };

    [[nodiscard]] bool is_tier_runnable_on_host(IsaTier tier) noexcept {
        if (!keisan::dispatch::is_tier_compiled(tier)) {
            return false;
        }
        if (tier == IsaTier::scalar) {
            return true;
        }
        const IsaTier active = keisan::dispatch::active_isa();
        if (tier == active) {
            return true;
        }
        if (active == IsaTier::avx512) {
            return tier == IsaTier::sse2 || tier == IsaTier::avx2;
        }
        if (active == IsaTier::avx2) {
            return tier == IsaTier::sse2;
        }
        return false;
    }

    template<typename T>
    [[nodiscard]] constexpr T rel_tol_scale() noexcept {
        if constexpr (std::is_same_v<T, float>) {
            return T{1e-4};
        } else {
            return T{1e-11};
        }
    }

    template<typename T>
    [[nodiscard]] T make_val(std::size_t idx, int seed) noexcept {
        const std::int64_t raw = static_cast<std::int64_t>((idx * 37u + static_cast<std::size_t>(seed) * 17u) % 97u) - 48;
        return static_cast<T>(raw) / static_cast<T>(23);
    }

    template<typename T>
    [[nodiscard]] T ref_dot(const T* a, const T* b, std::size_t n, T& abs_sum_out) noexcept {
        double sum = 0.0;
        double abs_sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double prod = static_cast<double>(a[i]) * static_cast<double>(b[i]);
            sum += prod;
            abs_sum += std::abs(prod);
        }
        abs_sum_out = static_cast<T>(abs_sum);
        return static_cast<T>(sum);
    }

    template<typename T>
    void ref_matvec(
        const T* A,
        const T* x,
        T* y,
        T* abs_sum_y,
        std::size_t rows,
        std::size_t cols
    ) noexcept {
        for (std::size_t r = 0; r < rows; ++r) {
            double sum = 0.0;
            double abs_sum = 0.0;
            const T* row = A + r * cols;
            for (std::size_t c = 0; c < cols; ++c) {
                const double prod = static_cast<double>(row[c]) * static_cast<double>(x[c]);
                sum += prod;
                abs_sum += std::abs(prod);
            }
            y[r] = static_cast<T>(sum);
            abs_sum_y[r] = static_cast<T>(abs_sum);
        }
    }

    template<typename T, typename IndexT>
    void ref_spmv(
        std::size_t rows,
        const IndexT* row_ptr,
        const IndexT* col_idx,
        const T* vals,
        const T* x,
        T* y,
        T* abs_sum_y
    ) noexcept {
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t start = static_cast<std::size_t>(row_ptr[r]);
            const std::size_t end = static_cast<std::size_t>(row_ptr[r + 1]);
            double sum = 0.0;
            double abs_sum = 0.0;
            for (std::size_t k = start; k < end; ++k) {
                const double prod = static_cast<double>(vals[k]) *
                                    static_cast<double>(x[static_cast<std::size_t>(col_idx[k])]);
                sum += prod;
                abs_sum += std::abs(prod);
            }
            y[r] = static_cast<T>(sum);
            abs_sum_y[r] = static_cast<T>(abs_sum);
        }
    }

    template<typename T>
    void ref_contract_axis(
        const T* in_data,
        T* out_data,
        T* abs_sum_out,
        std::size_t lane_width,
        std::size_t active_lanes,
        std::size_t inner,
        std::size_t outer,
        std::size_t n_in,
        std::size_t n_out,
        const T* op,
        std::size_t ld,
        bool accumulate
    ) noexcept {
        if (lane_width == 0 || outer == 0 || inner == 0 || n_out == 0) {
            return;
        }
        const std::size_t eff_active = (active_lanes < lane_width) ? active_lanes : lane_width;
        const std::size_t out_dofs = outer * n_out * inner;
        if (eff_active == 0 || n_in == 0) {
            if (!accumulate) {
                for (std::size_t d = 0; d < out_dofs; ++d) {
                    for (std::size_t l = 0; l < lane_width; ++l) {
                        out_data[d * lane_width + l] = T{0};
                        abs_sum_out[d * lane_width + l] = T{0};
                    }
                }
            } else {
                for (std::size_t d = 0; d < out_dofs; ++d) {
                    for (std::size_t l = 0; l < lane_width; ++l) {
                        abs_sum_out[d * lane_width + l] = std::abs(out_data[d * lane_width + l]);
                    }
                }
            }
            return;
        }
        const std::size_t in_fiber_stride = n_in * inner;
        const std::size_t out_fiber_stride = n_out * inner;
        for (std::size_t o = 0; o < outer; ++o) {
            const std::size_t in_base_o = o * in_fiber_stride;
            const std::size_t out_base_o = o * out_fiber_stride;
            for (std::size_t ii = 0; ii < inner; ++ii) {
                const std::size_t in_base = in_base_o + ii;
                const std::size_t out_base = out_base_o + ii;
                for (std::size_t r = 0; r < n_out; ++r) {
                    const T* op_row = op + r * ld;
                    T* out_row = out_data + (out_base + r * inner) * lane_width;
                    T* abs_row = abs_sum_out + (out_base + r * inner) * lane_width;
                    for (std::size_t l = 0; l < eff_active; ++l) {
                        double sum = accumulate ? static_cast<double>(out_row[l]) : 0.0;
                        double abs_sum = accumulate ? std::abs(static_cast<double>(out_row[l])) : 0.0;
                        for (std::size_t q = 0; q < n_in; ++q) {
                            const double prod = static_cast<double>(op_row[q]) *
                                                static_cast<double>(in_data[(in_base + q * inner) * lane_width + l]);
                            sum += prod;
                            abs_sum += std::abs(prod);
                        }
                        out_row[l] = static_cast<T>(sum);
                        abs_row[l] = static_cast<T>(abs_sum);
                    }
                    if (!accumulate) {
                        for (std::size_t l = eff_active; l < lane_width; ++l) {
                            out_row[l] = T{0};
                            abs_row[l] = T{0};
                        }
                    } else {
                        for (std::size_t l = eff_active; l < lane_width; ++l) {
                            abs_row[l] = std::abs(out_row[l]);
                        }
                    }
                }
            }
        }
    }

    template<typename T>
    void test_dot_differential() {
        constexpr std::array<std::size_t, 22> kLengths = {
            0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 129, 257, 1025
        };
        constexpr std::size_t kMaxOff = 4;
        std::vector<T> a_buf(1025 + kMaxOff, T{0});
        std::vector<T> b_buf(1025 + kMaxOff, T{0});
        for (std::size_t i = 0; i < a_buf.size(); ++i) {
            a_buf[i] = make_val<T>(i, 3);
            b_buf[i] = make_val<T>(i, 11);
        }

        const IsaTier active = keisan::dispatch::active_isa();
        for (const std::size_t n : kLengths) {
            for (std::size_t off = 0; off < kMaxOff; ++off) {
                const T* a = a_buf.data() + off;
                const T* b = b_buf.data() + off;
                T abs_sum{0};
                const T ref = ref_dot(a, b, n, abs_sum);
                const T tol = rel_tol_scale<T>() * (T{1} + abs_sum);

                const T dispatched = keisan::dispatch::dot(a, b, n);
                EXPECT_NEAR(dispatched, ref, tol);

                const T default_res = keisan::dot(
                    std::span<const T>(a, n),
                    std::span<const T>(b, n)
                );
                EXPECT_NEAR(dispatched, default_res, tol);

                const T active_tier_res = keisan::dispatch::dot_for_tier(active, a, b, n);
                EXPECT_EQ(dispatched, active_tier_res);

                for (const IsaTier tier : kAllTiers) {
                    if (!is_tier_runnable_on_host(tier)) {
                        continue;
                    }
                    const T tier_res = keisan::dispatch::dot_for_tier(tier, a, b, n);
                    EXPECT_NEAR(tier_res, ref, tol);
                    EXPECT_NEAR(tier_res, dispatched, tol);
                }
            }
        }

        // Verify NaN and Inf propagation
        std::array<T, 19> nan_a{};
        std::array<T, 19> nan_b{};
        nan_a.fill(T{1});
        nan_b.fill(T{2});
        nan_a[17] = std::numeric_limits<T>::quiet_NaN();
        EXPECT_TRUE(std::isnan(keisan::dispatch::dot(nan_a.data(), nan_b.data(), nan_a.size())));
        EXPECT_TRUE(std::isnan(keisan::dispatch::dot_for_tier(IsaTier::scalar, nan_a.data(), nan_b.data(), nan_a.size())));

        nan_a[17] = std::numeric_limits<T>::infinity();
        EXPECT_TRUE(std::isinf(keisan::dispatch::dot(nan_a.data(), nan_b.data(), nan_a.size())));
    }

    template<typename T>
    void test_matvec_differential() {
        constexpr std::array<std::pair<std::size_t, std::size_t>, 13> kShapes = {{
            {0, 0}, {0, 5}, {5, 0}, {1, 1}, {1, 17}, {3, 19}, {4, 33},
            {7, 15}, {8, 65}, {12, 31}, {13, 9}, {15, 17}, {37, 49}
        }};
        const IsaTier active = keisan::dispatch::active_isa();

        for (const auto [rows, cols] : kShapes) {
            constexpr std::size_t kOff = 1;
            std::vector<T> a_buf(rows * cols + kOff, T{0});
            std::vector<T> x_buf(cols + kOff, T{0});
            for (std::size_t i = 0; i < rows * cols; ++i) {
                a_buf[kOff + i] = make_val<T>(i, 5);
            }
            for (std::size_t c = 0; c < cols; ++c) {
                x_buf[kOff + c] = make_val<T>(c, 13);
            }

            std::vector<T> y_ref(rows, T{-99});
            std::vector<T> abs_ref(rows, T{0});
            std::vector<T> y_disp(rows, T{-77});
            std::vector<T> y_def(rows, T{-66});
            std::vector<T> y_tier(rows, T{-55});

            ref_matvec(a_buf.data() + kOff, x_buf.data() + kOff, y_ref.data(), abs_ref.data(), rows, cols);
            keisan::dispatch::matvec(a_buf.data() + kOff, x_buf.data() + kOff, y_disp.data(), rows, cols);
            keisan::matvec(a_buf.data() + kOff, x_buf.data() + kOff, y_def.data(), rows, cols);

            for (std::size_t r = 0; r < rows; ++r) {
                if (cols == 0) {
                    // Matches keisan::matvec contract: cols == 0 returns without modifying y.
                    EXPECT_EQ(y_disp[r], T{-77});
                    EXPECT_EQ(y_def[r], T{-66});
                    continue;
                }
                const T tol = rel_tol_scale<T>() * (T{1} + abs_ref[r]);
                EXPECT_NEAR(y_disp[r], y_ref[r], tol);
                EXPECT_NEAR(y_disp[r], y_def[r], tol);
            }

            keisan::dispatch::matvec_for_tier(active, a_buf.data() + kOff, x_buf.data() + kOff, y_tier.data(), rows, cols);
            if (cols == 0) {
                for (std::size_t r = 0; r < rows; ++r) {
                    EXPECT_EQ(y_tier[r], T{-55});
                }
            } else {
                EXPECT_EQ(y_disp, y_tier);
            }

            for (const IsaTier tier : kAllTiers) {
                if (!is_tier_runnable_on_host(tier)) {
                    continue;
                }
                std::fill(y_tier.begin(), y_tier.end(), T{-44});
                keisan::dispatch::matvec_for_tier(tier, a_buf.data() + kOff, x_buf.data() + kOff, y_tier.data(), rows, cols);
                for (std::size_t r = 0; r < rows; ++r) {
                    if (cols == 0) {
                        EXPECT_EQ(y_tier[r], T{-44});
                        continue;
                    }
                    const T tol = rel_tol_scale<T>() * (T{1} + abs_ref[r]);
                    EXPECT_NEAR(y_tier[r], y_ref[r], tol);
                    EXPECT_NEAR(y_tier[r], y_disp[r], tol);
                }
            }
        }
    }

    template<typename T, typename IndexT>
    void test_spmv_differential() {
        const IsaTier active = keisan::dispatch::active_isa();

        // Empty matrices (rows == 0, cols == 0, nnz == 0)
        {
            std::vector<IndexT> rp = {0, 0, 0, 0};
            std::vector<T> y(3, T{42});
            keisan::dispatch::spmv(3, 4, rp.data(), nullptr, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), y.data());
            for (const T v : y) {
                EXPECT_EQ(v, T{0});
            }
            keisan::dispatch::spmv(0, 4, rp.data(), nullptr, static_cast<const T*>(nullptr), static_cast<const T*>(nullptr), y.data());
        }

        // Mixed row lengths 0..20 including empty rows and unaligned value/x pointers
        constexpr std::size_t kRows = 25;
        constexpr std::size_t kCols = 64;
        std::vector<IndexT> row_ptr(kRows + 1, 0);
        std::vector<IndexT> col_idx;
        std::vector<T> values_buf(1, T{0}); // offset +1 for unaligned check
        for (std::size_t r = 0; r < kRows; ++r) {
            const std::size_t len = (r == 2 || r == 11) ? 0u : ((r * 3u) % 21u);
            for (std::size_t k = 0; k < len; ++k) {
                col_idx.push_back(static_cast<IndexT>((r * 7u + k * 5u) % kCols));
                values_buf.push_back(make_val<T>(col_idx.size(), 9));
            }
            row_ptr[r + 1] = static_cast<IndexT>(col_idx.size());
        }
        std::vector<T> x_buf(kCols + 1, T{0});
        for (std::size_t c = 0; c < kCols; ++c) {
            x_buf[1 + c] = make_val<T>(c, 19);
        }

        const T* vals = values_buf.data() + 1;
        const T* x = x_buf.data() + 1;
        std::vector<T> y_ref(kRows, T{-1});
        std::vector<T> abs_ref(kRows, T{0});
        std::vector<T> y_disp(kRows, T{-2});
        std::vector<T> y_def(kRows, T{-3});
        std::vector<T> y_tier(kRows, T{-4});

        ref_spmv(kRows, row_ptr.data(), col_idx.data(), vals, x, y_ref.data(), abs_ref.data());
        keisan::dispatch::spmv(kRows, kCols, row_ptr.data(), col_idx.data(), vals, x, y_disp.data());

        const keisan::CsrMatrixView<const T, IndexT> view(
            kRows, kCols, row_ptr.data(), col_idx.data(), vals
        );
        keisan::spmv(view, std::span<const T>(x, kCols), std::span<T>(y_def));

        for (std::size_t r = 0; r < kRows; ++r) {
            const T tol = rel_tol_scale<T>() * (T{1} + abs_ref[r]);
            EXPECT_NEAR(y_disp[r], y_ref[r], tol);
            EXPECT_NEAR(y_disp[r], y_def[r], tol);
        }

        keisan::dispatch::spmv_for_tier(active, kRows, kCols, row_ptr.data(), col_idx.data(), vals, x, y_tier.data());
        EXPECT_EQ(y_disp, y_tier);

        for (const IsaTier tier : kAllTiers) {
            if (!is_tier_runnable_on_host(tier)) {
                continue;
            }
            std::fill(y_tier.begin(), y_tier.end(), T{-5});
            keisan::dispatch::spmv_for_tier(tier, kRows, kCols, row_ptr.data(), col_idx.data(), vals, x, y_tier.data());
            for (std::size_t r = 0; r < kRows; ++r) {
                const T tol = rel_tol_scale<T>() * (T{1} + abs_ref[r]);
                EXPECT_NEAR(y_tier[r], y_ref[r], tol);
                EXPECT_NEAR(y_tier[r], y_disp[r], tol);
            }
        }
    }

    template<typename T>
    void test_contract_axis_differential() {
        constexpr std::array<std::size_t, 8> kLaneWidths = {1, 2, 3, 4, 7, 8, 16, 17};
        struct Case {
            std::size_t inner;
            std::size_t outer;
            std::size_t n_in;
            std::size_t n_out;
            std::size_t ld_extra;
        };
        constexpr std::array<Case, 6> kCases = {{
            {1, 1, 0, 3, 0},
            {1, 1, 4, 0, 0},
            {1, 9, 4, 5, 0},
            {3, 4, 5, 4, 2},
            {6, 2, 3, 6, 1},
            {4, 3, 4, 4, 0}
        }};
        const IsaTier active = keisan::dispatch::active_isa();

        for (const std::size_t lw : kLaneWidths) {
            const std::size_t partial = (lw > 1) ? (lw - 1) : 1;
            const std::array<std::size_t, 3> actives = {0, partial, lw};
            for (const Case& tc : kCases) {
                const std::size_t ld = tc.n_in + tc.ld_extra;
                const std::size_t in_dofs = tc.outer * tc.n_in * tc.inner;
                const std::size_t out_dofs = tc.outer * tc.n_out * tc.inner;

                std::vector<T> in_buf(in_dofs * lw + 1, T{0});
                std::vector<T> op_buf(tc.n_out * ld + 1, T{0});
                for (std::size_t i = 0; i < in_dofs * lw; ++i) {
                    in_buf[1 + i] = make_val<T>(i, 7);
                }
                for (std::size_t i = 0; i < tc.n_out * ld; ++i) {
                    op_buf[1 + i] = make_val<T>(i, 23);
                }
                std::vector<T> out_init(out_dofs * lw, T{0});
                for (std::size_t i = 0; i < out_init.size(); ++i) {
                    out_init[i] = static_cast<T>(100.0) + make_val<T>(i, 31);
                }

                for (const std::size_t active_lanes : actives) {
                    for (const bool accumulate : {false, true}) {
                        std::vector<T> y_ref = out_init;
                        std::vector<T> abs_ref(out_dofs * lw, T{0});
                        std::vector<T> y_disp = out_init;
                        std::vector<T> y_tier = out_init;

                        ref_contract_axis(
                            in_buf.data() + 1, y_ref.data(), abs_ref.data(),
                            lw, active_lanes, tc.inner, tc.outer, tc.n_in, tc.n_out,
                            op_buf.data() + 1, ld, accumulate
                        );
                        keisan::dispatch::contract_axis(
                            in_buf.data() + 1, y_disp.data(),
                            lw, active_lanes, tc.inner, tc.outer, tc.n_in, tc.n_out,
                            op_buf.data() + 1, ld, accumulate
                        );

                        for (std::size_t i = 0; i < y_ref.size(); ++i) {
                            const T tol = rel_tol_scale<T>() * (T{1} + abs_ref[i]);
                            EXPECT_NEAR(y_disp[i], y_ref[i], tol);
                        }

                        // Verify inactive tail lanes strictly zeroed on overwrite or preserved on accumulate
                        for (std::size_t d = 0; d < out_dofs; ++d) {
                            for (std::size_t l = active_lanes; l < lw; ++l) {
                                const std::size_t idx = d * lw + l;
                                if (accumulate) {
                                    EXPECT_EQ(y_disp[idx], out_init[idx]);
                                } else {
                                    EXPECT_EQ(y_disp[idx], T{0});
                                }
                            }
                        }

                        keisan::dispatch::contract_axis_for_tier(
                            active, in_buf.data() + 1, y_tier.data(),
                            lw, active_lanes, tc.inner, tc.outer, tc.n_in, tc.n_out,
                            op_buf.data() + 1, ld, accumulate
                        );
                        EXPECT_EQ(y_disp, y_tier);

                        for (const IsaTier tier : kAllTiers) {
                            if (!is_tier_runnable_on_host(tier)) {
                                continue;
                            }
                            y_tier = out_init;
                            keisan::dispatch::contract_axis_for_tier(
                                tier, in_buf.data() + 1, y_tier.data(),
                                lw, active_lanes, tc.inner, tc.outer, tc.n_in, tc.n_out,
                                op_buf.data() + 1, ld, accumulate
                            );
                            for (std::size_t i = 0; i < y_ref.size(); ++i) {
                                const T tol = rel_tol_scale<T>() * (T{1} + abs_ref[i]);
                                EXPECT_NEAR(y_tier[i], y_ref[i], tol);
                            }
                        }
                    }
                }
            }
        }

        // Cross-check directly against keisan::matrix_free::contract_axis for default_lane_width<T>()
        constexpr std::size_t kDefLW = keisan::matrix_free::default_lane_width<T>();
        constexpr std::size_t kNx = 3, kNy = 4, kNz = 2, kNout = 5;
        const std::size_t in_dofs = kNx * kNy * kNz;
        const std::size_t out_dofs = kNx * kNout * kNz;
        std::vector<T> in_mf(in_dofs * kDefLW);
        std::vector<T> op_mf(kNout * kNy);
        std::vector<T> out_mf(out_dofs * kDefLW, T{0});
        std::vector<T> out_dp(out_dofs * kDefLW, T{0});
        for (std::size_t i = 0; i < in_mf.size(); ++i) {
            in_mf[i] = make_val<T>(i, 29);
        }
        for (std::size_t i = 0; i < op_mf.size(); ++i) {
            op_mf[i] = make_val<T>(i, 41);
        }
        const keisan::matrix_free::EntityBatchView<const T, kDefLW> in_view{in_mf.data(), in_dofs, kDefLW};
        const keisan::matrix_free::EntityBatchView<T, kDefLW> out_view{out_mf.data(), out_dofs, kDefLW};
        keisan::matrix_free::contract_axis(
            in_view, out_view,
            keisan::matrix_free::DgTensorExtents::make_3d(kNx, kNy, kNz),
            keisan::matrix_free::TensorAxis::Y,
            op_mf.data(), kNout, kNy, false
        );
        keisan::dispatch::contract_axis(
            in_mf.data(), out_dp.data(),
            kDefLW, kDefLW, kNx, kNz, kNy, kNout,
            op_mf.data(), kNy, false
        );
        for (std::size_t i = 0; i < out_mf.size(); ++i) {
            const T tol = rel_tol_scale<T>() * (T{1} + std::abs(out_mf[i]));
            EXPECT_NEAR(out_dp[i], out_mf[i], tol);
        }
    }

} // namespace

TEST(RuntimeDispatchTest, TierMetadataIsConsistent) {
    EXPECT_TRUE(keisan::dispatch::is_tier_compiled(IsaTier::scalar));
    const IsaTier detected = keisan::dispatch::detect_isa();
    const IsaTier active = keisan::dispatch::active_isa();
    EXPECT_EQ(detected, active);
    EXPECT_TRUE(keisan::dispatch::is_tier_compiled(active));
    EXPECT_FALSE(std::string_view(keisan::dispatch::isa_tier_name(active)).empty());
    EXPECT_STREQ(keisan::dispatch::isa_tier_name(IsaTier::scalar), "scalar");
    EXPECT_STREQ(keisan::dispatch::isa_tier_name(IsaTier::sse2), "sse2");
    EXPECT_STREQ(keisan::dispatch::isa_tier_name(IsaTier::avx2), "avx2");
    EXPECT_STREQ(keisan::dispatch::isa_tier_name(IsaTier::avx512), "avx512");
    EXPECT_STREQ(keisan::dispatch::isa_tier_name(IsaTier::neon), "neon");
}

TEST(RuntimeDispatchTest, DotDifferentialDoubleAndFloat) {
    test_dot_differential<double>();
    test_dot_differential<float>();
}

TEST(RuntimeDispatchTest, MatvecDifferentialDoubleAndFloat) {
    test_matvec_differential<double>();
    test_matvec_differential<float>();
}

TEST(RuntimeDispatchTest, SpmvDifferentialDoubleFloatAndIndices) {
    test_spmv_differential<double, std::size_t>();
    test_spmv_differential<float, std::size_t>();
    test_spmv_differential<double, std::uint32_t>();
    test_spmv_differential<float, std::uint32_t>();
}

TEST(RuntimeDispatchTest, ContractAxisDifferentialDoubleAndFloat) {
    test_contract_axis_differential<double>();
    test_contract_axis_differential<float>();
}

TEST(RuntimeDispatchTest, ZeroMallocHotPaths) {
    constexpr std::size_t kN = 129;
    std::array<double, kN> a{};
    std::array<double, kN> b{};
    std::array<double, 16 * 17> mat{};
    std::array<double, 17> x{};
    std::array<double, 16> y{};
    std::array<std::size_t, 5> rp = {0, 2, 5, 8, 12};
    std::array<std::size_t, 12> ci = {0, 3, 1, 2, 4, 0, 2, 5, 1, 2, 3, 5};
    std::array<double, 12> vals{};
    std::array<double, 4> sy{};
    std::array<double, 2 * 3 * 4 * 8> in_dg{};
    std::array<double, 2 * 5 * 4 * 8> out_dg{};
    std::array<double, 5 * 3> op_dg{};

    a.fill(1.25);
    b.fill(0.5);
    mat.fill(0.75);
    x.fill(2.0);
    vals.fill(1.5);
    in_dg.fill(0.25);
    op_dg.fill(1.0);

    volatile double sink = 0.0;
    {
        ZeroMallocGuard guard("dispatch_hot_paths");
        const IsaTier active = keisan::dispatch::active_isa();
        sink = static_cast<double>(static_cast<int>(active));
        sink = keisan::dispatch::dot(a.data(), b.data(), kN);
        keisan::dispatch::matvec(mat.data(), x.data(), y.data(), 16, 17);
        keisan::dispatch::spmv(4, 6, rp.data(), ci.data(), vals.data(), x.data(), sy.data());
        keisan::dispatch::contract_axis(
            in_dg.data(), out_dg.data(), 8, 7, 2, 4, 3, 5, op_dg.data(), 3, false
        );
        sink = y[0] + sy[0] + out_dg[0];
    }
    EXPECT_TRUE(std::isfinite(sink));
}

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
TEST(RuntimeDispatchTest, SpanWrappersRejectSizeMismatch) {
    std::array<double, 4> a{1.0, 2.0, 3.0, 4.0};
    std::array<double, 3> b{1.0, 2.0, 3.0};
    EXPECT_THROW(
        static_cast<void>(keisan::dispatch::dot(std::span<const double>(a), std::span<const double>(b))),
        std::invalid_argument
    );
    std::array<double, 6> mat{};
    std::array<double, 2> x{};
    std::array<double, 2> y{};
    EXPECT_THROW(
        keisan::dispatch::matvec(std::span<const double>(mat), std::span<const double>(x), std::span<double>(y), 3, 3),
        std::invalid_argument
    );
}
#endif

TEST(RuntimeDispatchTest, ConcurrentHotCallsAgree) {
    constexpr int kThreads = 8;
    constexpr std::size_t kN = 257;
    std::vector<double> a(kN, 1.5);
    std::vector<double> b(kN, 2.0);
    const double expected_dot = keisan::dispatch::dot(a.data(), b.data(), kN);
    const IsaTier expected_tier = keisan::dispatch::active_isa();

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    std::array<double, kThreads> results{};
    std::array<IsaTier, kThreads> tiers{};
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            tiers[static_cast<std::size_t>(t)] = keisan::dispatch::active_isa();
            double last = 0.0;
            for (int iter = 0; iter < 64; ++iter) {
                last = keisan::dispatch::dot(a.data(), b.data(), kN);
            }
            results[static_cast<std::size_t>(t)] = last;
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    for (int t = 0; t < kThreads; ++t) {
        EXPECT_EQ(tiers[static_cast<std::size_t>(t)], expected_tier);
        EXPECT_EQ(results[static_cast<std::size_t>(t)], expected_dot);
    }
}
