#include "common.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using namespace keisan_diff;

template<typename T>
Eigen::Matrix<T, Eigen::Dynamic, 1> to_eigen_col(const std::vector<T>& v) {
    return to_eigen_vec(std::span<const T>(v));
}

template<typename T>
void expect_complex_scalar_near(
    std::complex<T> actual, std::complex<T> expected,
    Tolerance tol, std::string_view label
) {
    expect_scalars_near(actual.real(), expected.real(), tol, std::string(label) + ".real");
    expect_scalars_near(actual.imag(), expected.imag(), tol, std::string(label) + ".imag");
}

template<typename T>
std::vector<std::complex<T>> make_complex_vector(Rng& rng, std::size_t n, T lo = T{-1}, T hi = T{1}) {
    std::vector<std::complex<T>> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = std::complex<T>(rng.uniform<T>(lo, hi), rng.uniform<T>(lo, hi));
    }
    return out;
}

template<typename T>
Eigen::Matrix<std::complex<T>, Eigen::Dynamic, 1> to_eigen_complex(
    const std::vector<std::complex<T>>& v
) {
    Eigen::Matrix<std::complex<T>, Eigen::Dynamic, 1> out(static_cast<Eigen::Index>(v.size()));
    for (std::size_t i = 0; i < v.size(); ++i) {
        out(static_cast<Eigen::Index>(i)) = v[i];
    }
    return out;
}

template<typename T>
void run_reduction_tests(std::size_t n) {
    using namespace keisan::ops;
    Rng rng(0x5000ULL + n + sizeof(T));
    const double scale_factor = std::max(1.0, std::sqrt(static_cast<double>(n)));
    const Tolerance tol = std::is_same_v<T, float>
        ? Tolerance{1e-5 * scale_factor, 1e-5}
        : Tolerance{1e-12 * scale_factor, 1e-12};

    const auto u = rng.make_vector<T>(n, T{-2}, T{2});
    const auto v = rng.make_vector<T>(n, T{-2}, T{2});
    const auto eu = to_eigen_col(u);
    const auto ev = to_eigen_col(v);

    const T eigen_sum = (n == 0) ? T{0} : eu.sum();
    const T eigen_dot = (n == 0) ? T{0} : eu.dot(ev);
    const T eigen_norm2_sq = (n == 0) ? T{0} : eu.squaredNorm();
    const T eigen_norm2 = (n == 0) ? T{0} : eu.norm();
    const T eigen_norm1 = (n == 0) ? T{0} : eu.template lpNorm<1>();
    const T eigen_norm_inf = (n == 0) ? T{0} : eu.template lpNorm<Eigen::Infinity>();

    // Sum policies & variants
    const T s_repro = keisan::sum_reproducible(u);
    const T s_policy_repro = keisan::sum(u, keisan::ReductionPolicy::REPRODUCIBLE);
    const T s_par_repro = keisan::sum_parallel(u, keisan::ReductionPolicy::REPRODUCIBLE);
    EXPECT_TRUE(s_repro == s_policy_repro && s_repro == s_par_repro)
        << "sum reproducible variants must be bit-identical";

    expect_scalars_near(keisan::sum(u, keisan::ReductionPolicy::FAST), eigen_sum, tol, "sum FAST");
    expect_scalars_near(s_repro, eigen_sum, tol, "sum REPRODUCIBLE");
    expect_scalars_near(keisan::sum(u, keisan::ReductionPolicy::COMPENSATED), eigen_sum, tol, "sum COMPENSATED");
    expect_scalars_near(keisan::sum_deterministic(u), eigen_sum, tol, "sum_deterministic");
    expect_scalars_near(keisan::sum_compensated(u), eigen_sum, tol, "sum_compensated");
    expect_scalars_near(keisan::sum_parallel(u, keisan::ReductionPolicy::FAST), eigen_sum, tol, "sum_parallel FAST");
    expect_scalars_near(s_par_repro, eigen_sum, tol, "sum_parallel REPRODUCIBLE");
    expect_scalars_near(keisan::sum_parallel(u, keisan::ReductionPolicy::COMPENSATED), eigen_sum, tol, "sum_parallel COMPENSATED");

    // Sum of expression
    expect_scalars_near(keisan::sum(u + v * T{2}), (n == 0) ? T{0} : (eu + ev * T{2}).sum(), tol, "sum(expr)");

    // Dot policies & operator|
    const T d_repro = keisan::dot_reproducible(u, v);
    const T d_policy_repro = keisan::dot(u, v, keisan::ReductionPolicy::REPRODUCIBLE);
    const T d_par_repro = keisan::dot_parallel(u, v, keisan::ReductionPolicy::REPRODUCIBLE);
    EXPECT_TRUE(d_repro == d_policy_repro && d_repro == d_par_repro)
        << "dot reproducible variants must be bit-identical";

    expect_scalars_near(keisan::dot(u, v, keisan::ReductionPolicy::FAST), eigen_dot, tol, "dot FAST");
    expect_scalars_near(d_repro, eigen_dot, tol, "dot REPRODUCIBLE");
    expect_scalars_near(keisan::dot(u, v, keisan::ReductionPolicy::COMPENSATED), eigen_dot, tol, "dot COMPENSATED");
    expect_scalars_near(keisan::dot_deterministic(u, v), eigen_dot, tol, "dot_deterministic");
    expect_scalars_near(keisan::dot_compensated(u, v), eigen_dot, tol, "dot_compensated");
    expect_scalars_near(keisan::dot_parallel(u, v, keisan::ReductionPolicy::FAST), eigen_dot, tol, "dot_parallel FAST");
    expect_scalars_near(d_par_repro, eigen_dot, tol, "dot_parallel REPRODUCIBLE");
    expect_scalars_near(keisan::dot_parallel(u, v, keisan::ReductionPolicy::COMPENSATED), eigen_dot, tol, "dot_parallel COMPENSATED");
    expect_scalars_near(u | v, eigen_dot, tol, "u | v");
    expect_scalars_near(keisan::dot_conj(u, v), eigen_dot, tol, "real dot_conj");

    // Norms across policies
    expect_scalars_near(keisan::norm_l2_squared(u, keisan::ReductionPolicy::FAST), eigen_norm2_sq, tol, "norm_l2_squared FAST");
    expect_scalars_near(keisan::norm_l2_squared(u, keisan::ReductionPolicy::REPRODUCIBLE), eigen_norm2_sq, tol, "norm_l2_squared REPRODUCIBLE");
    expect_scalars_near(keisan::norm_l2_squared(u, keisan::ReductionPolicy::COMPENSATED), eigen_norm2_sq, tol, "norm_l2_squared COMPENSATED");

    expect_scalars_near(keisan::norm_l2(u, keisan::ReductionPolicy::FAST), eigen_norm2, tol, "norm_l2 FAST");
    expect_scalars_near(keisan::norm_l2(u, keisan::ReductionPolicy::REPRODUCIBLE), eigen_norm2, tol, "norm_l2 REPRODUCIBLE");
    expect_scalars_near(keisan::norm_l2(u, keisan::ReductionPolicy::COMPENSATED), eigen_norm2, tol, "norm_l2 COMPENSATED");
    expect_scalars_near(keisan::norm(u), eigen_norm2, tol, "norm");
    expect_scalars_near(keisan::norm_l2_parallel(u, keisan::ReductionPolicy::FAST), eigen_norm2, tol, "norm_l2_parallel FAST");
    expect_scalars_near(keisan::norm_l2_parallel(u, keisan::ReductionPolicy::REPRODUCIBLE), eigen_norm2, tol, "norm_l2_parallel REPRODUCIBLE");

    expect_scalars_near(keisan::norm_l1(u, keisan::ReductionPolicy::FAST), eigen_norm1, tol, "norm_l1 FAST");
    expect_scalars_near(keisan::norm_l1(u, keisan::ReductionPolicy::REPRODUCIBLE), eigen_norm1, tol, "norm_l1 REPRODUCIBLE");
    expect_scalars_near(keisan::norm_l1(u, keisan::ReductionPolicy::COMPENSATED), eigen_norm1, tol, "norm_l1 COMPENSATED");
    expect_scalars_near(keisan::norm_l1_parallel(u, keisan::ReductionPolicy::FAST), eigen_norm1, tol, "norm_l1_parallel FAST");
    expect_scalars_near(keisan::norm_l1_parallel(u, keisan::ReductionPolicy::REPRODUCIBLE), eigen_norm1, tol, "norm_l1_parallel REPRODUCIBLE");

    expect_scalars_near(keisan::norm_inf(u), eigen_norm_inf, Tolerance::for_type<T>(), "norm_inf");
    expect_scalars_near(keisan::norm_inf_parallel(u), eigen_norm_inf, Tolerance::for_type<T>(), "norm_inf_parallel");

    // reduce_min / reduce_max (only valid for n > 0)
    if (n > 0) {
        expect_scalars_near(keisan::reduce_min(u), eu.minCoeff(), Tolerance::for_type<T>(), "reduce_min");
        expect_scalars_near(keisan::reduce_max(u), eu.maxCoeff(), Tolerance::for_type<T>(), "reduce_max");
        expect_scalars_near(keisan::reduce_min(u + T{1}), (eu.array() + T{1}).minCoeff(), Tolerance::for_type<T>(), "reduce_min(expr)");
        expect_scalars_near(keisan::reduce_max(u - v), (eu - ev).maxCoeff(), Tolerance::for_type<T>(), "reduce_max(expr)");
    }
}

template<typename T>
void run_complex_reduction_tests(std::size_t n) {
    using namespace keisan::ops;
    using C = std::complex<T>;
    Rng rng(0x6000ULL + n + sizeof(T));
    const double scale_factor = std::max(1.0, std::sqrt(static_cast<double>(n)));
    const Tolerance vec_tol = Tolerance::for_type<T>();
    const Tolerance red_tol = std::is_same_v<T, float>
        ? Tolerance{1e-5 * scale_factor, 1e-5}
        : Tolerance{1e-12 * scale_factor, 1e-12};

    const auto u = make_complex_vector<T>(rng, n, T{-2}, T{2});
    const auto v = make_complex_vector<T>(rng, n, T{-2}, T{2});
    const auto eu = to_eigen_complex(u);
    const auto ev = to_eigen_complex(v);

    const C eigen_sum = (n == 0) ? C{0, 0} : eu.sum();
    // Eigen's dot(v) conjugates *this (u); transpose()*v is unconjugated dot
    const C eigen_dot_conj = (n == 0) ? C{0, 0} : eu.dot(ev);
    const C eigen_dot_unconj = (n == 0) ? C{0, 0} : (eu.transpose() * ev)(0, 0);

    expect_complex_scalar_near(keisan::sum(u), eigen_sum, red_tol, "complex sum");
    expect_complex_scalar_near(keisan::sum_reproducible(u), eigen_sum, red_tol, "complex sum_reproducible");
    expect_complex_scalar_near(keisan::sum_compensated(u), eigen_sum, red_tol, "complex sum_compensated");
    expect_complex_scalar_near(keisan::dot(u, v), eigen_dot_unconj, red_tol, "complex dot");
    expect_complex_scalar_near(keisan::dot_reproducible(u, v), eigen_dot_unconj, red_tol, "complex dot_reproducible");
    expect_complex_scalar_near(keisan::dot_conj(u, v), eigen_dot_conj, red_tol, "complex dot_conj");
    expect_complex_scalar_near(
        keisan::dot_conj(u, v, keisan::ReductionPolicy::REPRODUCIBLE),
        eigen_dot_conj, red_tol, "complex dot_conj REPRODUCIBLE"
    );
    expect_complex_scalar_near(
        keisan::dot_conj_compensated(u, v), eigen_dot_conj, red_tol, "complex dot_conj_compensated"
    );
    expect_complex_scalar_near(u | v, eigen_dot_conj, red_tol, "complex u | v");

    const T eigen_norm2 = (n == 0) ? T{0} : eu.norm();
    const T eigen_norm2_sq = (n == 0) ? T{0} : eu.squaredNorm();
    const T eigen_norm1 = (n == 0) ? T{0} : eu.cwiseAbs().sum();
    const T eigen_norm_inf = (n == 0) ? T{0} : eu.cwiseAbs().maxCoeff();

    expect_scalars_near(keisan::norm_l2(u), eigen_norm2, red_tol, "complex norm_l2");
    expect_scalars_near(keisan::norm_l2_squared(u), eigen_norm2_sq, red_tol, "complex norm_l2_squared");
    expect_scalars_near(keisan::norm_l1(u), eigen_norm1, red_tol, "complex norm_l1");
    expect_scalars_near(keisan::norm_inf(u), eigen_norm_inf, vec_tol, "complex norm_inf");
}

} // namespace

TEST(EigenKreduceTest, SmallAndMedium) {
    KEISAN_CONTRACT("reduce.sum.policies", "reduce.dot.policies", "reduce.norm.policies", "reduce.minmax.policies");
    const std::array<std::size_t, 8> sizes = {0, 1, 3, 7, 15, 16, 33, 1025};
    for (std::size_t n : sizes) {
        run_reduction_tests<float>(n);
        run_reduction_tests<double>(n);
    }
}

TEST(EigenKreduceTest, LargeParallelThreshold) {
    KEISAN_CONTRACT("reduce.parallel.determinism", "reduce.sum.policies", "reduce.dot.policies");
    // 131073 > 131072 (OpenMP parallel threshold) and not a multiple of SIMD width
    run_reduction_tests<float>(131073);
    run_reduction_tests<double>(131073);
}

TEST(EigenKreduceTest, ComplexFloatDouble) {
    KEISAN_CONTRACT("reduce.complex.reference", "reduce.sum.policies", "reduce.dot.policies");
    const std::array<std::size_t, 6> sizes = {0, 1, 7, 16, 33, 257};
    for (std::size_t n : sizes) {
        run_complex_reduction_tests<float>(n);
        run_complex_reduction_tests<double>(n);
    }
}

TEST(EigenKreduceTest, StridedSpanAndContainers) {
    KEISAN_CONTRACT("kmem.strided_span.contract", "reduce.sum.policies", "reduce.dot.policies");
    using namespace keisan::ops;
    constexpr std::size_t n = 37;
    constexpr std::size_t stride = 3;
    Rng rng(0x8888ULL);
    const auto tol = Tolerance::for_type<double>();

    const auto u = rng.make_vector<double>(n, -3.0, 3.0);
    const auto v = rng.make_vector<double>(n, -3.0, 3.0);
    std::vector<double> u_buf(n * stride, 999.0);
    std::vector<double> v_buf(n * stride, -999.0);
    keisan::StridedSpan<double> su(u_buf.data(), n, stride);
    keisan::StridedSpan<double> sv(v_buf.data(), n, stride);
    su <<= u;
    sv <<= v;

    const auto eu = to_eigen_col(u);
    const auto ev = to_eigen_col(v);

    expect_scalars_near(keisan::sum(su), eu.sum(), tol, "StridedSpan sum");
    expect_scalars_near(keisan::sum_reproducible(su), eu.sum(), tol, "StridedSpan sum_reproducible");
    expect_scalars_near(keisan::sum_compensated(su), eu.sum(), tol, "StridedSpan sum_compensated");
    expect_scalars_near(keisan::dot(su, sv), eu.dot(ev), tol, "StridedSpan dot");
    expect_scalars_near(su | sv, eu.dot(ev), tol, "StridedSpan |");
    expect_scalars_near(keisan::norm_l2(su), eu.norm(), tol, "StridedSpan norm_l2");
    expect_scalars_near(keisan::norm_l2_squared(su), eu.squaredNorm(), tol, "StridedSpan norm_l2_squared");
    expect_scalars_near(keisan::norm_l1(su), eu.lpNorm<1>(), tol, "StridedSpan norm_l1");
    expect_scalars_near(keisan::norm_inf(su), eu.lpNorm<Eigen::Infinity>(), tol, "StridedSpan norm_inf");
    expect_scalars_near(keisan::reduce_min(su), eu.minCoeff(), tol, "StridedSpan reduce_min");
    expect_scalars_near(keisan::reduce_max(su), eu.maxCoeff(), tol, "StridedSpan reduce_max");

    // aligned_vector & std::array reductions
    const auto av = rng.make_aligned_vector<double>(n, -2.0, 2.0);
    const auto eav = to_eigen_vec(std::span<const double>(av));
    expect_scalars_near(keisan::sum(av), eav.sum(), tol, "aligned_vector sum");
    expect_scalars_near(keisan::norm_l2(av), eav.norm(), tol, "aligned_vector norm_l2");

    std::array<double, 7> arr = {-5.5, 2.0, -1.0, 4.25, 0.5, -3.0, 6.5};
    Eigen::VectorXd earr(7);
    for (std::size_t i = 0; i < 7; ++i) {
        earr(static_cast<Eigen::Index>(i)) = arr[i];
    }
    expect_scalars_near(keisan::sum(arr), earr.sum(), tol, "std::array sum");
    expect_scalars_near(keisan::norm(arr), earr.norm(), tol, "std::array norm");
    expect_scalars_near(keisan::reduce_min(arr), earr.minCoeff(), tol, "std::array reduce_min");
    expect_scalars_near(keisan::reduce_max(arr), earr.maxCoeff(), tol, "std::array reduce_max");
}

TEST(EigenKreduceTest, CompensatedAndMixedAcc) {
    KEISAN_CONTRACT("reduce.compensated.accuracy", "reduce.mixed_types.reference");
    // Ill-conditioned cancellation: [1e8f, 1.0f, -1e8f, 2.0f, ...]
    constexpr std::size_t n = 400;
    std::vector<float> vf(n);
    std::vector<float> wf(n);
    Eigen::VectorXd ed(n);
    Eigen::VectorXd ewd(n);
    for (std::size_t i = 0; i < n; i += 4) {
        vf[i + 0] = 1e8f;
        ed(static_cast<Eigen::Index>(i + 0)) = 1e8;
        vf[i + 1] = 1.0f;
        ed(static_cast<Eigen::Index>(i + 1)) = 1.0;
        vf[i + 2] = -1e8f;
        ed(static_cast<Eigen::Index>(i + 2)) = -1e8;
        vf[i + 3] = 2.0f;
        ed(static_cast<Eigen::Index>(i + 3)) = 2.0;

        wf[i + 0] = 1.0f;
        ewd(static_cast<Eigen::Index>(i + 0)) = 1.0;
        wf[i + 1] = 3.0f;
        ewd(static_cast<Eigen::Index>(i + 1)) = 3.0;
        wf[i + 2] = 1.0f;
        ewd(static_cast<Eigen::Index>(i + 2)) = 1.0;
        wf[i + 3] = 0.5f;
        ewd(static_cast<Eigen::Index>(i + 3)) = 0.5;
    }
    const double true_sum = ed.sum(); // 300.0
    const double true_dot = ed.dot(ewd); // 400.0

    const float comp_sum = keisan::sum_compensated(vf);
    expect_scalars_near(static_cast<double>(comp_sum), true_sum, Tolerance{1e-4, 1e-4}, "sum_compensated cancellation");

    // Explicit AccT = double on float vectors
    expect_scalars_near(keisan::sum<double>(vf), true_sum, Tolerance{1e-12, 1e-12}, "sum<double>(float_vec)");
    expect_scalars_near(keisan::sum_compensated<double>(vf), true_sum, Tolerance{1e-12, 1e-12}, "sum_compensated<double>");
    expect_scalars_near(keisan::dot<double>(vf, wf), true_dot, Tolerance{1e-12, 1e-12}, "dot<double>(float_vec)");
    expect_scalars_near(keisan::dot_compensated<double>(vf, wf), true_dot, Tolerance{1e-12, 1e-12}, "dot_compensated<double>");
    expect_scalars_near(keisan::norm_l2<double>(wf), ewd.norm(), Tolerance{1e-12, 1e-12}, "norm_l2<double>");
    expect_scalars_near(keisan::norm<double>(wf), ewd.norm(), Tolerance{1e-12, 1e-12}, "norm<double>");
    expect_scalars_near(keisan::norm_l2_squared<double>(wf), ewd.squaredNorm(), Tolerance{1e-12, 1e-12}, "norm_l2_squared<double>");
    expect_scalars_near(keisan::norm_l1<double>(wf), ewd.lpNorm<1>(), Tolerance{1e-12, 1e-12}, "norm_l1<double>");
    expect_scalars_near(keisan::norm_l2_parallel<double>(wf), ewd.norm(), Tolerance{1e-12, 1e-12}, "norm_l2_parallel<double>");
    expect_scalars_near(keisan::norm_l1_parallel<double>(wf), ewd.lpNorm<1>(), Tolerance{1e-12, 1e-12}, "norm_l1_parallel<double>");

    // Mixed-type dot(float_vec, double_vec)
    std::vector<double> wd(n);
    for (std::size_t i = 0; i < n; ++i) {
        wd[i] = static_cast<double>(wf[i]);
    }
    expect_scalars_near(keisan::dot(vf, wd), true_dot, Tolerance{1e-12, 1e-12}, "dot(float, double)");
    expect_scalars_near(keisan::dot_reproducible(vf, wd), true_dot, Tolerance{1e-12, 1e-12}, "dot_reproducible(float, double)");
    expect_scalars_near(keisan::dot_deterministic(vf, wd), true_dot, Tolerance{1e-12, 1e-12}, "dot_deterministic(float, double)");
    expect_scalars_near(keisan::dot_compensated(vf, wd), true_dot, Tolerance{1e-12, 1e-12}, "dot_compensated(float, double)");
    expect_scalars_near(keisan::dot_parallel(vf, wd), true_dot, Tolerance{1e-12, 1e-12}, "dot_parallel(float, double)");
}

TEST(EigenKreduceTest, NormL2ExtremeScales) {
    KEISAN_CONTRACT("reduce.norm.edge_scales");
    {
        std::vector<double> huge = {1e200, 2e200, -2e200};
        const auto ehuge = to_eigen_col(huge);
        expect_scalars_near(keisan::norm_l2(huge), ehuge.stableNorm(), Tolerance::for_type<double>(), "norm_l2 huge double");
    }
    {
        std::vector<double> tiny = {1e-200, 2e-200, -2e-200};
        const auto etiny = to_eigen_col(tiny);
        expect_scalars_near(keisan::norm_l2(tiny), etiny.stableNorm(), Tolerance{1e-212, 1e-12}, "norm_l2 tiny double");
    }
    {
        std::vector<float> huge_f = {1e25f, 2e25f, -2e25f};
        const auto ehuge_f = to_eigen_col(huge_f);
        expect_scalars_near(keisan::norm_l2(huge_f), ehuge_f.stableNorm(), Tolerance{1e20, 1e-5}, "norm_l2 huge float");
    }
}
