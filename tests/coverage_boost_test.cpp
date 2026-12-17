#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "keisan/keisan.hpp"

namespace {

inline void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "coverage_boost_test failed: %s\n", msg);
        std::abort();
    }
}

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
template<typename Fn>
void expect_throws(Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, "expected std::exception");
}
#endif

void test_kmem_branches() {
    using namespace keisan;
    using namespace keisan::detail;

    // WorkspaceArena move-assignment (self and non-self)
    WorkspaceArena a(512);
    auto sp1 = a.allocate<double>(4);
    require(sp1.size() == 4, "sp1 size");

    WorkspaceArena b(1024);
    auto sp2 = b.allocate<double>(8);
    require(sp2.size() == 8, "sp2 size");
    b = std::move(a);
    require(b.capacity() == 512, "b capacity after move");
    require(a.capacity() == 0, "a capacity after move");

    // plan_arena_allocate edge cases
    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
    require(plan_arena_allocate(100, 50, 1, sizeof(double)).status == ArenaAllocStatus::capacity_exceeded, "offset > cap");
    require(plan_arena_allocate(max_sz - 8, max_sz, 1, sizeof(double)).status == ArenaAllocStatus::capacity_exceeded, "align overflow");
    require(plan_arena_allocate(0, 1024, max_sz / sizeof(double) + 1, sizeof(double)).status == ArenaAllocStatus::overflow, "count overflow");
    require(plan_arena_allocate(0, 1024, 0, sizeof(double)).status == ArenaAllocStatus::ok, "count 0");

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    // aligned_allocator overflow
    aligned_allocator<double, 64> alloc;
    expect_throws([&]() {
        (void)alloc.allocate(max_sz / sizeof(double) + 1);
    });

    // WorkspaceArena overflow & capacity_exceeded throws
    WorkspaceArena a0(0);
    expect_throws([&]() { (void)a0.allocate<double>(1); });
    expect_throws([&]() { (void)a0.allocate<double>(max_sz / sizeof(double) + 1); });
#endif
}

void test_views_branches() {
    using namespace keisan;
    using namespace keisan::detail;

    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();

    // Leaf check error statuses
    require(check_matrix_span_bounds(0, 5, 0) == ViewCheckStatus::ok, "mat 0x5");
    require(check_matrix_span_bounds(max_sz / 2 + 1, 2, max_sz) == ViewCheckStatus::overflow, "mat overflow");
    require(check_matrix_span_bounds(4, 4, 15) == ViewCheckStatus::size_too_small, "mat small");

    require(check_matrix_mdspan_strides(2, 2, 2, 2) == ViewCheckStatus::invalid_stride, "mat col_stride");
    require(check_matrix_mdspan_strides(2, 4, 3, 1) == ViewCheckStatus::invalid_stride, "mat row_stride");

    require(check_matrix_subview(4, 4, 5, 0, 1, 1) == ViewCheckStatus::out_of_range, "mat subview off");
    require(check_matrix_subview(4, 4, 2, 0, 3, 1) == ViewCheckStatus::out_of_range, "mat subview len");

    require(check_tensor3d_span_bounds(0, 2, 2, 0) == ViewCheckStatus::ok, "t3 0x2x2");
    require(check_tensor3d_span_bounds(max_sz / 2 + 1, 2, 1, max_sz) == ViewCheckStatus::overflow, "t3 overflow");
    require(check_tensor3d_span_bounds(2, 2, 2, 7) == ViewCheckStatus::size_too_small, "t3 small");

    require(check_tensor3d_mdspan_strides(2, 2, 2, 2, 2, 4) == ViewCheckStatus::invalid_stride, "t3 sx");
    require(check_tensor3d_mdspan_strides(4, 2, 2, 1, 3, 6) == ViewCheckStatus::invalid_stride, "t3 sy");
    require(check_tensor3d_mdspan_strides(2, 2, 2, 1, max_sz / 2 + 1, 4) == ViewCheckStatus::overflow, "t3 sy overflow");
    require(check_tensor3d_mdspan_strides(2, 2, 2, 1, 2, 3) == ViewCheckStatus::invalid_stride, "t3 sz");

    require(check_tensor3d_subview(2, 2, 2, 3, 0, 0, 1, 1, 1) == ViewCheckStatus::out_of_range, "t3 subview");

    // MatrixView & TensorView3D wrapper exception paths
    std::vector<double> mdata(12, 1.0);
#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    expect_throws([&]() { MatrixView<double> m(std::span<double>(mdata), 4, 4); });
#endif
    MatrixView<double> mat(std::span<double>(mdata), 3, 4);
#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    expect_throws([&]() { (void)mat.subview(2, 0, 2, 2); });
#endif

    std::vector<double> tdata(64, 1.0);
#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    expect_throws([&]() { TensorView3D<double> t(std::span<double>(tdata), 5, 5, 5); });
#endif
    TensorView3D<double> ten(std::span<double>(tdata), 4, 4, 4);
#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    expect_throws([&]() { (void)ten.subview(3, 0, 0, 2, 2, 2); });
#endif

    // Non-contiguous subview contract_axis along Axis::X + aliased non-contiguous writeback
    auto sub_in = ten.subview(0, 0, 0, 2, 2, 2); // non-contiguous because stride_y=4 > nx=2
    require(!sub_in.is_contiguous(), "sub_in non-contiguous");
    std::vector<double> mat_buf(4, 0.5);
    MatrixView<const double> op(std::span<const double>(mat_buf), 2, 2);
    // Aliased output (sub_in == sub_out) exercises non-contiguous copy-out (:913-921) and Axis::X strided loop (:974-988)
    auto sub_out = ten.subview(0, 0, 0, 2, 2, 2);
    contract_axis<Axis::X>(op, sub_in, sub_out);
}

void test_sparse_branches() {
    using namespace keisan;
    using namespace keisan::detail;

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
    expect_throws([&]() { (void)checked_add_size(max_sz, 1, "overflow"); });
    expect_throws([&]() { (void)checked_mul_size(max_sz, 2, "overflow"); });

    expect_throws([&]() { (void)validate_csr_row_ptr<int>(2, nullptr); });
    int bad_base[3] = {1, 1, 2};
    expect_throws([&]() { (void)validate_csr_row_ptr<int>(2, bad_base); });
    int bad_mono[3] = {0, 2, 1};
    expect_throws([&]() { (void)validate_csr_row_ptr<int>(2, bad_mono); });

    expect_throws([&]() { validate_csr_col_idx<int>(2, 2, nullptr); });
    int bad_col[2] = {0, 2};
    expect_throws([&]() { validate_csr_col_idx<int>(2, 2, bad_col); });
#endif

    // Batched SoA LU: singular lane must leave sentinel output untouched
    constexpr std::size_t N = 2;
    constexpr std::size_t B = 4;
    std::vector<std::vector<double>> a_soa(N * N, std::vector<double>(B, 0.0));
    std::vector<std::vector<double>> lu_soa(N * N, std::vector<double>(B, 999.0));
    std::vector<std::vector<std::uint8_t>> piv_soa(N - 1, std::vector<std::uint8_t>(B, 77));
    for (std::size_t b = 0; b < B; ++b) {
        if (b != 1) {
            a_soa[0][b] = 2.0;
            a_soa[3][b] = 2.0;
        }
    }
    const double* a_ptrs[4] = {a_soa[0].data(), a_soa[1].data(), a_soa[2].data(), a_soa[3].data()};
    double* lu_ptrs[4] = {lu_soa[0].data(), lu_soa[1].data(), lu_soa[2].data(), lu_soa[3].data()};
    std::uint8_t* piv_ptrs[1] = {piv_soa[0].data()};
    const auto lu_res = keisan::detail::try_lu_factor_batched_soa_impl<2, double, std::uint8_t>(a_ptrs, lu_ptrs, piv_ptrs, B);
    require(!lu_res.ok && lu_res.failed_batch_index == 1, "lu_res singular at lane 1");
    for (std::size_t idx = 0; idx < 4; ++idx) {
        require(lu_soa[idx][1] == 999.0, "singular lane LU untouched");
    }
    require(piv_soa[0][1] == 77, "singular lane pivot untouched");

    // Krylov non_finite preservation: overflow/NaN must leave x at initial finite value
    {
        const int rp[3] = {0, 1, 2};
        const int ci[2] = {0, 1};
        const double vals[2] = {1e308, 1e308};
        const keisan::CsrMatrixView<const double, const int> A(2, 2, rp, ci, vals);
        const double b[2] = {1e200, 1e200};

        double x_cg[2] = {10.0, -10.0};
        std::vector<double> sc_cg(keisan::cg_scratch_size(2));
        const auto res_cg = keisan::cg_solve(A, std::span<const double>(b, 2), std::span<double>(x_cg, 2), std::span<double>(sc_cg), 1e-8, 5);
        require(res_cg.status == keisan::KrylovStatus::non_finite, "cg non_finite");
        require(std::isfinite(x_cg[0]) && x_cg[0] == 10.0 && x_cg[1] == -10.0, "cg preserved finite x");

        double x_bi[2] = {10.0, -10.0};
        std::vector<double> sc_bi(keisan::bicgstab_scratch_size(2));
        const auto res_bi = keisan::bicgstab_solve(A, std::span<const double>(b, 2), std::span<double>(x_bi, 2), std::span<double>(sc_bi), 1e-8, 5);
        require(res_bi.status == keisan::KrylovStatus::non_finite, "bicgstab non_finite");
        require(std::isfinite(x_bi[0]) && x_bi[0] == 10.0 && x_bi[1] == -10.0, "bicgstab preserved finite x");

        double x_gm[2] = {10.0, -10.0};
        std::vector<double> sc_gm(keisan::gmres_scratch_size(2, 2));
        const auto res_gm = keisan::gmres_solve(A, std::span<const double>(b, 2), std::span<double>(x_gm, 2), std::span<double>(sc_gm), 2, 1e-8, 5);
        require(res_gm.status == keisan::KrylovStatus::non_finite, "gmres non_finite");
        require(std::isfinite(x_gm[0]) && x_gm[0] == 10.0 && x_gm[1] == -10.0, "gmres preserved finite x");
    }
}

void test_bug_hunter_regressions() {
    // 1. hunter-mem:BUG-1: OpenMP narrowing in-place batched contraction (double -> float)
    {
        constexpr std::size_t batch_size = 64;
        constexpr std::size_t dim = 4; // in_elem = out_elem = 64 <= 1024, total_out = 4096
        std::vector<float> op(dim * dim, 0.0f);
        for (std::size_t i = 0; i < dim; ++i) {
            op[i * dim + i] = 2.0f;
        }
        std::vector<double> in_ref(batch_size * 64);
        for (std::size_t i = 0; i < in_ref.size(); ++i) {
            in_ref[i] = static_cast<double>((i % 13) + 1);
        }
        std::vector<float> out_ref(batch_size * 64, 0.0f);
        keisan::contract_axis_batched<0>(op.data(), in_ref.data(), out_ref.data(), dim, dim, dim, dim, batch_size);

        std::vector<double> in_place_buf = in_ref;
        float* out_aliased = reinterpret_cast<float*>(in_place_buf.data());
        keisan::contract_axis_batched<0>(op.data(), in_place_buf.data(), out_aliased, dim, dim, dim, dim, batch_size);
        for (std::size_t i = 0; i < out_ref.size(); ++i) {
            require(out_aliased[i] == out_ref[i], "narrowing in-place contract_axis_batched matches non-aliased reference");
        }
    }

    // 2. hunter-core:BUG-1: simd::abs(complex<T>) NaN propagation in norm_inf / norm_l1
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        std::vector<std::complex<double>> vec(11, {1.0, 2.0});
        vec[1] = {qnan, 3.0};
        require(std::isnan(keisan::norm_inf(vec)), "norm_inf complex(NaN, finite) returns NaN");
        require(std::isnan(keisan::norm_l1(vec)), "norm_l1 complex(NaN, finite) returns NaN");

        std::vector<std::complex<double>> vec_inf(11, {1.0, 2.0});
        vec_inf[2] = {inf, qnan};
        require(std::isinf(keisan::norm_inf(vec_inf)), "norm_inf complex(inf, NaN) returns +inf");
    }

    // 3. hunter-core:BUG-2: norm_l2 complex(NaN, 0.0) NaN propagation
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::vector<std::complex<double>> vec(8, {0.0, 0.0});
        vec[3] = {qnan, 0.0};
        require(std::isnan(keisan::norm_l2(vec)), "norm_l2 complex(NaN, 0.0) returns NaN");
    }

    // 4. hunter-core:BUG-3: OpAbs(-0.0) returns +0.0 consistently across SIMD and scalar tail
    {
        std::vector<double> in(17, -0.0);
        std::vector<double> out(17, -1.0);
        keisan::assign(out, keisan::abs(in));
        for (std::size_t i = 0; i < out.size(); ++i) {
            require(out[i] == 0.0 && !std::signbit(out[i]), "abs(-0.0) clears sign bit on SIMD and scalar tail");
        }
    }
}

} // namespace

int main() {
    test_kmem_branches();
    test_views_branches();
    test_sparse_branches();
    test_bug_hunter_regressions();
    return 0;
}
