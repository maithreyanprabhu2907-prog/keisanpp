#include <keisan/keisan.hpp>

#if defined(KEISAN_HAS_XSIMD_BENCH) && KEISAN_HAS_XSIMD_BENCH
#include <xsimd/xsimd.hpp>
#define KEISAN_BENCH_WITH_XSIMD 1
#else
#define KEISAN_BENCH_WITH_XSIMD 0
#endif

#if defined(KEISAN_HAS_SLEEF_BENCH) && KEISAN_HAS_SLEEF_BENCH && \
    (defined(__AVX512F__) || defined(__AVX2__) || defined(KEISAN_HAS_NEON))
#include <sleef.h>
#define KEISAN_BENCH_WITH_SLEEF 1
#else
#define KEISAN_BENCH_WITH_SLEEF 0
#endif

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#define KEISAN_BENCH_HAS_LINUX_PERF 1
#else
#define KEISAN_BENCH_HAS_LINUX_PERF 0
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#include <x86intrin.h>
#define KEISAN_BENCH_HAS_RDTSC 1
#else
#define KEISAN_BENCH_HAS_RDTSC 0
#endif

namespace {

using Clock = std::chrono::steady_clock;

inline std::uint64_t read_tsc() noexcept {
#if KEISAN_BENCH_HAS_RDTSC
    _mm_lfence();
    const std::uint64_t t = __rdtsc();
    _mm_lfence();
    return t;
#else
    return 0;
#endif
}

struct PerfSample {
    std::uint64_t cycles = 0;
    std::uint64_t insns = 0;
    bool valid = false;
};

struct PerfCounterGroup {
#if KEISAN_BENCH_HAS_LINUX_PERF
    int fd_cycles = -1;
    int fd_insns = -1;

    static int open_hw(std::uint64_t config, int group_fd) noexcept {
        struct perf_event_attr pe;
        std::memset(&pe, 0, sizeof(pe));
        pe.type = PERF_TYPE_HARDWARE;
        pe.size = static_cast<std::uint32_t>(sizeof(pe));
        pe.config = config;
        pe.disabled = (group_fd < 0) ? 1u : 0u;
        pe.exclude_kernel = 1u;
        pe.exclude_hv = 1u;
        pe.read_format = PERF_FORMAT_GROUP;
        const long fd = syscall(__NR_perf_event_open, &pe, 0, -1, group_fd, 0);
        return (fd >= 0) ? static_cast<int>(fd) : -1;
    }

    PerfCounterGroup() noexcept {
        fd_cycles = open_hw(PERF_COUNT_HW_CPU_CYCLES, -1);
        if (fd_cycles >= 0) {
            fd_insns = open_hw(PERF_COUNT_HW_INSTRUCTIONS, fd_cycles);
            if (fd_insns < 0) {
                close(fd_cycles);
                fd_cycles = -1;
            }
        }
    }

    ~PerfCounterGroup() {
        if (fd_insns >= 0) close(fd_insns);
        if (fd_cycles >= 0) close(fd_cycles);
    }

    PerfCounterGroup(const PerfCounterGroup&) = delete;
    PerfCounterGroup& operator=(const PerfCounterGroup&) = delete;

    [[nodiscard]] bool available() const noexcept {
        return fd_cycles >= 0 && fd_insns >= 0;
    }

    void start() const noexcept {
        if (!available()) return;
        ioctl(fd_cycles, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
        ioctl(fd_cycles, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
    }

    [[nodiscard]] PerfSample stop() const noexcept {
        if (!available()) return {};
        ioctl(fd_cycles, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
        struct {
            std::uint64_t nr;
            std::uint64_t cycles;
            std::uint64_t insns;
        } buf{0, 0, 0};
        const ssize_t n = read(fd_cycles, &buf, sizeof(buf));
        if (n == static_cast<ssize_t>(sizeof(buf)) && buf.nr == 2) {
            return PerfSample{buf.cycles, buf.insns, true};
        }
        return {};
    }
#else
    [[nodiscard]] bool available() const noexcept { return false; }
    void start() const noexcept {}
    [[nodiscard]] PerfSample stop() const noexcept { return {}; }
#endif
};

PerfCounterGroup& perf_group() noexcept {
    static PerfCounterGroup g;
    return g;
}

double g_last_std_cy = 0.0;
double g_last_k_cy = 0.0;
double g_last_x_cy = 0.0;
double g_last_sl_cy = 0.0;
std::uint64_t g_last_std_hw_cycles = 0;
std::uint64_t g_last_k_hw_cycles = 0;
std::uint64_t g_last_x_hw_cycles = 0;
std::uint64_t g_last_sl_hw_cycles = 0;
std::uint64_t g_last_std_hw_insns = 0;
std::uint64_t g_last_k_hw_insns = 0;
std::uint64_t g_last_x_hw_insns = 0;
std::uint64_t g_last_sl_hw_insns = 0;
double g_last_iqr_pct = 0.0;
std::string g_current_tier = "stream";

inline std::uint64_t median_u64(std::vector<std::uint64_t>& v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

inline std::uint64_t ulp_distance(float a, float b) noexcept {
    if (std::isnan(a) && std::isnan(b)) return 0;
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<std::uint64_t>::max();
    if (a == b) return 0;
    if (std::isinf(a) || std::isinf(b)) return std::numeric_limits<std::uint64_t>::max();
    auto to_ord = [](float x) noexcept -> std::uint32_t {
        const auto u = std::bit_cast<std::uint32_t>(x);
        return (u & 0x80000000u) ? (0x80000000u - (u & 0x7FFFFFFFu)) : (u + 0x80000000u);
    };
    const std::uint32_t oa = to_ord(a);
    const std::uint32_t ob = to_ord(b);
    return (oa >= ob) ? static_cast<std::uint64_t>(oa - ob) : static_cast<std::uint64_t>(ob - oa);
}

inline std::uint64_t ulp_distance(double a, double b) noexcept {
    if (std::isnan(a) && std::isnan(b)) return 0;
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<std::uint64_t>::max();
    if (a == b) return 0;
    if (std::isinf(a) || std::isinf(b)) return std::numeric_limits<std::uint64_t>::max();
    auto to_ord = [](double x) noexcept -> std::uint64_t {
        const auto u = std::bit_cast<std::uint64_t>(x);
        return (u & 0x8000000000000000ULL)
            ? (0x8000000000000000ULL - (u & 0x7FFFFFFFFFFFFFFFULL))
            : (u + 0x8000000000000000ULL);
    };
    const std::uint64_t oa = to_ord(a);
    const std::uint64_t ob = to_ord(b);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

template<typename T>
inline void update_max_ulp(std::uint64_t& max_ulp, T a, T b) noexcept {
    const std::uint64_t d = ulp_distance(a, b);
    if (d > max_ulp) {
        max_ulp = d;
    }
}

#if KEISAN_BENCH_WITH_XSIMD
template<typename T>
using XsimdVec = std::vector<T, xsimd::aligned_allocator<T, 64>>;
#endif

#if KEISAN_BENCH_WITH_SLEEF
template<typename T>
struct SleefVecTraits;

#if defined(__AVX512F__)
#define K_SLEEF_ARCH_NAME "avx512f"
#define K_SLEEF_F(fn, acc) Sleef_##fn##f16_##acc##avx512f
#define K_SLEEF_D(fn, acc) Sleef_##fn##d8_##acc##avx512f
#define K_SLEEF_RAW_F(fn)  Sleef_##fn##f16_avx512f
#define K_SLEEF_RAW_D(fn)  Sleef_##fn##d8_avx512f
template<>
struct SleefVecTraits<float> {
    using vec = __m512;
    static constexpr std::size_t width = 16;
    static vec load(const float* p) noexcept { return _mm512_load_ps(p); }
    static void store(float* p, vec v) noexcept { _mm512_store_ps(p, v); }
    static vec set1(float s) noexcept { return _mm512_set1_ps(s); }
    static vec fmadd(vec a, vec b, vec c) noexcept { return _mm512_fmadd_ps(a, b, c); }
    static vec neg(vec v) noexcept { return _mm512_sub_ps(_mm512_setzero_ps(), v); }
    static auto sincos_u10(vec v) noexcept { return Sleef_sincosf16_u10avx512f(v); }
};
template<>
struct SleefVecTraits<double> {
    using vec = __m512d;
    static constexpr std::size_t width = 8;
    static vec load(const double* p) noexcept { return _mm512_load_pd(p); }
    static void store(double* p, vec v) noexcept { _mm512_store_pd(p, v); }
    static vec set1(double s) noexcept { return _mm512_set1_pd(s); }
    static vec fmadd(vec a, vec b, vec c) noexcept { return _mm512_fmadd_pd(a, b, c); }
    static vec neg(vec v) noexcept { return _mm512_sub_pd(_mm512_setzero_pd(), v); }
    static auto sincos_u10(vec v) noexcept { return Sleef_sincosd8_u10avx512f(v); }
};
#elif defined(__AVX2__)
#define K_SLEEF_ARCH_NAME "avx2"
#define K_SLEEF_F(fn, acc) Sleef_##fn##f8_##acc##avx2
#define K_SLEEF_D(fn, acc) Sleef_##fn##d4_##acc##avx2
#define K_SLEEF_RAW_F(fn)  Sleef_##fn##f8_avx2
#define K_SLEEF_RAW_D(fn)  Sleef_##fn##d4_avx2
template<>
struct SleefVecTraits<float> {
    using vec = __m256;
    static constexpr std::size_t width = 8;
    static vec load(const float* p) noexcept { return _mm256_load_ps(p); }
    static void store(float* p, vec v) noexcept { _mm256_store_ps(p, v); }
    static vec set1(float s) noexcept { return _mm256_set1_ps(s); }
    static vec fmadd(vec a, vec b, vec c) noexcept { return _mm256_fmadd_ps(a, b, c); }
    static vec neg(vec v) noexcept { return _mm256_sub_ps(_mm256_setzero_ps(), v); }
    static auto sincos_u10(vec v) noexcept { return Sleef_sincosf8_u10avx2(v); }
};
template<>
struct SleefVecTraits<double> {
    using vec = __m256d;
    static constexpr std::size_t width = 4;
    static vec load(const double* p) noexcept { return _mm256_load_pd(p); }
    static void store(double* p, vec v) noexcept { _mm256_store_pd(p, v); }
    static vec set1(double s) noexcept { return _mm256_set1_pd(s); }
    static vec fmadd(vec a, vec b, vec c) noexcept { return _mm256_fmadd_pd(a, b, c); }
    static vec neg(vec v) noexcept { return _mm256_sub_pd(_mm256_setzero_pd(), v); }
    static auto sincos_u10(vec v) noexcept { return Sleef_sincosd4_u10avx2(v); }
};
#elif defined(KEISAN_HAS_NEON)
#define K_SLEEF_ARCH_NAME "advsimd"
#define K_SLEEF_F(fn, acc) Sleef_##fn##f4_##acc##advsimd
#define K_SLEEF_D(fn, acc) Sleef_##fn##d2_##acc##advsimd
#define K_SLEEF_RAW_F(fn)  Sleef_##fn##f4_advsimd
#define K_SLEEF_RAW_D(fn)  Sleef_##fn##d2_advsimd
template<>
struct SleefVecTraits<float> {
    using vec = float32x4_t;
    static constexpr std::size_t width = 4;
    static vec load(const float* p) noexcept { return vld1q_f32(std::assume_aligned<16>(p)); }
    static void store(float* p, vec v) noexcept { vst1q_f32(std::assume_aligned<16>(p), v); }
    static vec set1(float s) noexcept { return vdupq_n_f32(s); }
    static vec fmadd(vec a, vec b, vec c) noexcept { return vfmaq_f32(c, a, b); }
    static vec neg(vec v) noexcept { return vnegq_f32(v); }
    static auto sincos_u10(vec v) noexcept { return Sleef_sincosf4_u10advsimd(v); }
};
template<>
struct SleefVecTraits<double> {
    using vec = float64x2_t;
    static constexpr std::size_t width = 2;
    static vec load(const double* p) noexcept { return vld1q_f64(std::assume_aligned<16>(p)); }
    static void store(double* p, vec v) noexcept { vst1q_f64(std::assume_aligned<16>(p), v); }
    static vec set1(double s) noexcept { return vdupq_n_f64(s); }
    static vec fmadd(vec a, vec b, vec c) noexcept { return vfmaq_f64(c, a, b); }
    static vec neg(vec v) noexcept { return vnegq_f64(v); }
    static auto sincos_u10(vec v) noexcept { return Sleef_sincosd2_u10advsimd(v); }
};
#endif

template<typename T, typename VecFn, typename ScalarFn>
inline void sleef_unary_loop(const T* xp, T* op, std::size_t n, VecFn&& vfn, ScalarFn&& sfn) {
    using Tr = SleefVecTraits<T>;
    constexpr std::size_t W = Tr::width;
    const std::size_t vec_n = n - (n % W);
    for (std::size_t i = 0; i < vec_n; i += W) {
        Tr::store(op + i, vfn(Tr::load(xp + i)));
    }
    for (std::size_t i = vec_n; i < n; ++i) {
        op[i] = sfn(xp[i]);
    }
}

template<typename T, typename VecFn, typename ScalarFn>
inline void sleef_binary_loop(const T* ap, const T* bp, T* op, std::size_t n, VecFn&& vfn, ScalarFn&& sfn) {
    using Tr = SleefVecTraits<T>;
    constexpr std::size_t W = Tr::width;
    const std::size_t vec_n = n - (n % W);
    for (std::size_t i = 0; i < vec_n; i += W) {
        Tr::store(op + i, vfn(Tr::load(ap + i), Tr::load(bp + i)));
    }
    for (std::size_t i = vec_n; i < n; ++i) {
        op[i] = sfn(ap[i], bp[i]);
    }
}
#endif

constexpr int kWarmups = 3;
constexpr int kRuns = 9;

struct BenchRow {
    std::string tier;
    std::string group;
    std::string name;
    std::string type;
    std::size_t n;
    double std_ms;
    double keisan_ms;
    bool has_xsimd;
    double xsimd_ms;
    double std_melem_s;
    double keisan_melem_s;
    double xsimd_melem_s;
    double vs_std;
    double vs_xsimd;
    double spread_pct;
    double iqr_pct;
    double k_max_abs_diff;
    double x_max_abs_diff;
    std::uint64_t k_max_ulp;
    std::uint64_t x_max_ulp;
    double std_cy_per_el;
    double keisan_cy_per_el;
    double xsimd_cy_per_el;
    std::uint64_t std_hw_cycles;
    std::uint64_t keisan_hw_cycles;
    std::uint64_t xsimd_hw_cycles;
    std::uint64_t std_hw_insns;
    std::uint64_t keisan_hw_insns;
    std::uint64_t xsimd_hw_insns;
    bool has_sleef;
    double sleef_ms;
    double sleef_melem_s;
    double vs_sleef;
    double sl_max_abs_diff;
    std::uint64_t sl_max_ulp;
    double sleef_cy_per_el;
    std::uint64_t sleef_hw_cycles;
    std::uint64_t sleef_hw_insns;
};

volatile double g_sink = 0.0;

inline double spread_of(std::vector<double>& samples, double& median_out, double* iqr_out = nullptr) {
    std::sort(samples.begin(), samples.end());
    const std::size_t m = samples.size();
    median_out = samples[m / 2];
    if (iqr_out != nullptr) {
        const double q1 = samples[m / 4];
        const double q3 = samples[(3 * m) / 4];
        *iqr_out = (median_out > 0.0) ? (100.0 * (q3 - q1) / median_out) : 0.0;
    }
    return (median_out > 0.0) ? (100.0 * (samples.back() - samples.front()) / median_out) : 0.0;
}

inline void update_max_diff(double& max_diff, double a, double b) {
    const double d = std::abs(a - b);
    if (std::isnan(d) || d > max_diff) {
        max_diff = d;
    }
}

template<typename StdFn, typename KeisanFn, typename XsimdFn, typename SleefFn>
void measure_interleaved_4way_ms(
    StdFn&& std_fn,
    KeisanFn&& k_fn,
    XsimdFn&& x_fn,
    SleefFn&& sl_fn,
    bool enable_sleef,
    int warmups,
    int runs,
    double& out_std_ms,
    double& out_k_ms,
    double& out_x_ms,
    double& out_sl_ms,
    double& out_spread_pct
) {
    struct Entry {
        int id;
        std::vector<double>* t;
        std::vector<double>* cy;
        std::vector<std::uint64_t>* hwc;
        std::vector<std::uint64_t>* hwi;
    };
    for (int i = 0; i < warmups; ++i) {
        std_fn();
        k_fn();
#if KEISAN_BENCH_WITH_XSIMD
        x_fn();
#endif
#if KEISAN_BENCH_WITH_SLEEF
        if (enable_sleef) sl_fn();
#endif
    }
#if !KEISAN_BENCH_WITH_XSIMD
    (void)x_fn;
#endif
#if !KEISAN_BENCH_WITH_SLEEF
    (void)sl_fn;
    (void)enable_sleef;
#endif

    std::vector<double> st, kt, xt, slt;
    std::vector<double> scy, kcy, xcy, slcy;
    std::vector<std::uint64_t> shwc, khwc, xhwc, slhwc;
    std::vector<std::uint64_t> shwi, khwi, xhwi, slhwi;
    const auto sz = static_cast<std::size_t>(runs);
    st.reserve(sz); kt.reserve(sz); scy.reserve(sz); kcy.reserve(sz);
    shwc.reserve(sz); khwc.reserve(sz); shwi.reserve(sz); khwi.reserve(sz);
    std::vector<Entry> order_list = {
        {0, &st, &scy, &shwc, &shwi},
        {1, &kt, &kcy, &khwc, &khwi},
    };
#if KEISAN_BENCH_WITH_XSIMD
    xt.reserve(sz); xcy.reserve(sz); xhwc.reserve(sz); xhwi.reserve(sz);
    order_list.push_back({2, &xt, &xcy, &xhwc, &xhwi});
#endif
#if KEISAN_BENCH_WITH_SLEEF
    if (enable_sleef) {
        slt.reserve(sz); slcy.reserve(sz); slhwc.reserve(sz); slhwi.reserve(sz);
        order_list.push_back({3, &slt, &slcy, &slhwc, &slhwi});
    }
#endif
    PerfCounterGroup& perf = perf_group();
    auto run_one = [&](const Entry& e) {
        const auto t0 = Clock::now();
        perf.start();
        const std::uint64_t c0 = read_tsc();
        if (e.id == 0) std_fn();
        else if (e.id == 1) k_fn();
#if KEISAN_BENCH_WITH_XSIMD
        else if (e.id == 2) x_fn();
#endif
#if KEISAN_BENCH_WITH_SLEEF
        else if (e.id == 3) sl_fn();
#endif
        const std::uint64_t c1 = read_tsc();
        const PerfSample ps = perf.stop();
        const auto t1 = Clock::now();
        e.t->push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        e.cy->push_back(static_cast<double>(c1 - c0));
        if (ps.valid) { e.hwc->push_back(ps.cycles); e.hwi->push_back(ps.insns); }
    };

    const std::size_t n_way = order_list.size();
    for (int i = 0; i < runs; ++i) {
        const std::size_t rot = static_cast<std::size_t>(i) % n_way;
        for (std::size_t j = 0; j < n_way; ++j) {
            run_one(order_list[(rot + j) % n_way]);
        }
    }

    double s_iqr = 0.0, k_iqr = 0.0;
    double max_sp = std::max(spread_of(st, out_std_ms, &s_iqr), spread_of(kt, out_k_ms, &k_iqr));
    double max_iqr = std::max(s_iqr, k_iqr);
    (void)spread_of(scy, g_last_std_cy);
    (void)spread_of(kcy, g_last_k_cy);
    g_last_std_hw_cycles = median_u64(shwc);
    g_last_k_hw_cycles = median_u64(khwc);
    g_last_std_hw_insns = median_u64(shwi);
    g_last_k_hw_insns = median_u64(khwi);

#if KEISAN_BENCH_WITH_XSIMD
    double x_iqr = 0.0;
    max_sp = std::max(max_sp, spread_of(xt, out_x_ms, &x_iqr));
    max_iqr = std::max(max_iqr, x_iqr);
    (void)spread_of(xcy, g_last_x_cy);
    g_last_x_hw_cycles = median_u64(xhwc);
    g_last_x_hw_insns = median_u64(xhwi);
#else
    out_x_ms = 0.0; g_last_x_cy = 0.0; g_last_x_hw_cycles = 0; g_last_x_hw_insns = 0;
#endif
#if KEISAN_BENCH_WITH_SLEEF
    if (enable_sleef) {
        double sl_iqr = 0.0;
        max_sp = std::max(max_sp, spread_of(slt, out_sl_ms, &sl_iqr));
        max_iqr = std::max(max_iqr, sl_iqr);
        (void)spread_of(slcy, g_last_sl_cy);
        g_last_sl_hw_cycles = median_u64(slhwc);
        g_last_sl_hw_insns = median_u64(slhwi);
    } else {
        out_sl_ms = 0.0; g_last_sl_cy = 0.0; g_last_sl_hw_cycles = 0; g_last_sl_hw_insns = 0;
    }
#else
    out_sl_ms = 0.0; g_last_sl_cy = 0.0; g_last_sl_hw_cycles = 0; g_last_sl_hw_insns = 0;
#endif
    g_last_iqr_pct = max_iqr;
    out_spread_pct = max_sp;
}

#if KEISAN_BENCH_WITH_XSIMD
template<typename T, typename BatchFn, typename ScalarFn>
inline void xsimd_unary_loop(const T* xp, T* op, std::size_t n, BatchFn&& bfn, ScalarFn&& sfn) {
    using batch = xsimd::batch<T>;
    constexpr std::size_t W = batch::size;
    const std::size_t vec_n = n - (n % W);
    for (std::size_t i = 0; i < vec_n; i += W) {
        bfn(batch::load_aligned(xp + i)).store_aligned(op + i);
    }
    for (std::size_t i = vec_n; i < n; ++i) {
        op[i] = sfn(xp[i]);
    }
}

template<typename T, typename BatchFn, typename ScalarFn>
inline void xsimd_binary_loop(const T* ap, const T* bp, T* op, std::size_t n, BatchFn&& bfn, ScalarFn&& sfn) {
    using batch = xsimd::batch<T>;
    constexpr std::size_t W = batch::size;
    const std::size_t vec_n = n - (n % W);
    for (std::size_t i = 0; i < vec_n; i += W) {
        bfn(batch::load_aligned(ap + i), batch::load_aligned(bp + i)).store_aligned(op + i);
    }
    for (std::size_t i = vec_n; i < n; ++i) {
        op[i] = sfn(ap[i], bp[i]);
    }
}
#endif

inline BenchRow make_row(
    const std::string& group,
    const std::string& name,
    const std::string& type_label,
    std::size_t n,
    double std_ms,
    double k_ms,
    bool has_xsimd,
    double x_ms,
    double spread_pct,
    double k_max_diff,
    double x_max_diff,
    std::uint64_t k_max_ulp,
    std::uint64_t x_max_ulp,
    bool has_sleef = false,
    double sl_ms = 0.0,
    double sl_max_diff = 0.0,
    std::uint64_t sl_max_ulp = 0
) {
    const double n_me = static_cast<double>(n) / 1e6;
    const double std_me = n_me / (std_ms / 1e3);
    const double k_me = n_me / (k_ms / 1e3);
    const double x_me = has_xsimd ? (n_me / (x_ms / 1e3)) : 0.0;
    const double sl_me = has_sleef ? (n_me / (sl_ms / 1e3)) : 0.0;
    const double vs_std = std_ms / k_ms;
    const double vs_xsimd = has_xsimd ? (x_ms / k_ms) : 0.0;
    const double vs_sleef = has_sleef ? (sl_ms / k_ms) : 0.0;
    const double inv_n = (n > 0) ? (1.0 / static_cast<double>(n)) : 0.0;
    return {
        g_current_tier,
        group, name, type_label, n,
        std_ms, k_ms, has_xsimd, x_ms,
        std_me, k_me, x_me,
        vs_std, vs_xsimd, spread_pct, g_last_iqr_pct,
        k_max_diff, x_max_diff, k_max_ulp, x_max_ulp,
        g_last_std_cy * inv_n,
        g_last_k_cy * inv_n,
        has_xsimd ? (g_last_x_cy * inv_n) : 0.0,
        g_last_std_hw_cycles,
        g_last_k_hw_cycles,
        has_xsimd ? g_last_x_hw_cycles : 0,
        g_last_std_hw_insns,
        g_last_k_hw_insns,
        has_xsimd ? g_last_x_hw_insns : 0,
        has_sleef, sl_ms, sl_me, vs_sleef,
        sl_max_diff, sl_max_ulp,
        has_sleef ? (g_last_sl_cy * inv_n) : 0.0,
        has_sleef ? g_last_sl_hw_cycles : 0,
        has_sleef ? g_last_sl_hw_insns : 0
    };
}

template<typename T, typename KeisanExprFn, typename XsimdBatchFn, typename SleefVecFn, typename StdScalarFn>
void bench_unary(
    std::vector<BenchRow>& rows,
    const std::string& group,
    const std::string& name,
    const std::string& type_label,
    std::size_t n,
    T lo,
    T hi,
    std::uint64_t seed,
    KeisanExprFn kfn,
    XsimdBatchFn xfn,
    SleefVecFn slfn,
    StdScalarFn sfn
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(static_cast<double>(lo), static_cast<double>(hi));
    keisan::aligned_vector<T> x(n), out_k(n), out_s(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = static_cast<T>(dist(rng));
    }
#if KEISAN_BENCH_WITH_XSIMD
    XsimdVec<T> out_x(n);
#else
    (void)xfn;
#endif
#if KEISAN_BENCH_WITH_SLEEF
    keisan::aligned_vector<T> out_sl(n);
#else
    (void)slfn;
#endif

    auto run_std = [&]() {
        const T* xp = x.data();
        T* op = out_s.data();
        for (std::size_t i = 0; i < n; ++i) {
            op[i] = sfn(xp[i]);
        }
        g_sink = static_cast<double>(op[n / 2]);
    };
    auto run_keisan = [&]() {
        keisan::assign(out_k, kfn(x));
        g_sink = static_cast<double>(out_k[n / 2]);
    };
    auto run_xsimd = [&]() {
#if KEISAN_BENCH_WITH_XSIMD
        xsimd_unary_loop(x.data(), out_x.data(), n, xfn, sfn);
        g_sink = static_cast<double>(out_x[n / 2]);
#endif
    };
    auto run_sleef = [&]() {
#if KEISAN_BENCH_WITH_SLEEF
        sleef_unary_loop(x.data(), out_sl.data(), n, slfn, sfn);
        g_sink = static_cast<double>(out_sl[n / 2]);
#endif
    };

    double std_ms = 0.0, k_ms = 0.0, x_ms = 0.0, sl_ms = 0.0, spread = 0.0;
    measure_interleaved_4way_ms(run_std, run_keisan, run_xsimd, run_sleef,
                                KEISAN_BENCH_WITH_SLEEF == 1, kWarmups, kRuns,
                                std_ms, k_ms, x_ms, sl_ms, spread);

    double k_max_diff = 0.0, x_max_diff = 0.0, sl_max_diff = 0.0;
    std::uint64_t k_max_ulp = 0, x_max_ulp = 0, sl_max_ulp = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double sv = static_cast<double>(out_s[i]);
        update_max_diff(k_max_diff, static_cast<double>(out_k[i]), sv);
        update_max_ulp(k_max_ulp, out_k[i], out_s[i]);
#if KEISAN_BENCH_WITH_XSIMD
        update_max_diff(x_max_diff, static_cast<double>(out_x[i]), sv);
        update_max_ulp(x_max_ulp, out_x[i], out_s[i]);
#endif
#if KEISAN_BENCH_WITH_SLEEF
        update_max_diff(sl_max_diff, static_cast<double>(out_sl[i]), sv);
        update_max_ulp(sl_max_ulp, out_sl[i], out_s[i]);
#endif
    }

    rows.push_back(make_row(group, name, type_label, n, std_ms, k_ms,
                            KEISAN_BENCH_WITH_XSIMD == 1, x_ms, spread,
                            k_max_diff, x_max_diff, k_max_ulp, x_max_ulp,
                            KEISAN_BENCH_WITH_SLEEF == 1, sl_ms, sl_max_diff, sl_max_ulp));
}

template<typename T, typename KeisanExprFn, typename XsimdBatchFn, typename SleefVecFn, typename StdScalarFn>
void bench_binary(
    std::vector<BenchRow>& rows,
    const std::string& group,
    const std::string& name,
    const std::string& type_label,
    std::size_t n,
    T a_lo, T a_hi,
    T b_lo, T b_hi,
    std::uint64_t seed,
    KeisanExprFn kfn,
    XsimdBatchFn xfn,
    SleefVecFn slfn,
    StdScalarFn sfn
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> da(static_cast<double>(a_lo), static_cast<double>(a_hi));
    std::uniform_real_distribution<double> db(static_cast<double>(b_lo), static_cast<double>(b_hi));
    keisan::aligned_vector<T> a(n), b(n), out_k(n), out_s(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = static_cast<T>(da(rng));
        b[i] = static_cast<T>(db(rng));
    }
#if KEISAN_BENCH_WITH_XSIMD
    XsimdVec<T> out_x(n);
#else
    (void)xfn;
#endif
#if KEISAN_BENCH_WITH_SLEEF
    keisan::aligned_vector<T> out_sl(n);
#else
    (void)slfn;
#endif

    auto run_std = [&]() {
        const T* ap = a.data();
        const T* bp = b.data();
        T* op = out_s.data();
        for (std::size_t i = 0; i < n; ++i) {
            op[i] = sfn(ap[i], bp[i]);
        }
        g_sink = static_cast<double>(op[n / 2]);
    };
    auto run_keisan = [&]() {
        keisan::assign(out_k, kfn(a, b));
        g_sink = static_cast<double>(out_k[n / 2]);
    };
    auto run_xsimd = [&]() {
#if KEISAN_BENCH_WITH_XSIMD
        xsimd_binary_loop(a.data(), b.data(), out_x.data(), n, xfn, sfn);
        g_sink = static_cast<double>(out_x[n / 2]);
#endif
    };
    auto run_sleef = [&]() {
#if KEISAN_BENCH_WITH_SLEEF
        sleef_binary_loop(a.data(), b.data(), out_sl.data(), n, slfn, sfn);
        g_sink = static_cast<double>(out_sl[n / 2]);
#endif
    };

    double std_ms = 0.0, k_ms = 0.0, x_ms = 0.0, sl_ms = 0.0, spread = 0.0;
    measure_interleaved_4way_ms(run_std, run_keisan, run_xsimd, run_sleef,
                                KEISAN_BENCH_WITH_SLEEF == 1, kWarmups, kRuns,
                                std_ms, k_ms, x_ms, sl_ms, spread);

    double k_max_diff = 0.0, x_max_diff = 0.0, sl_max_diff = 0.0;
    std::uint64_t k_max_ulp = 0, x_max_ulp = 0, sl_max_ulp = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double sv = static_cast<double>(out_s[i]);
        update_max_diff(k_max_diff, static_cast<double>(out_k[i]), sv);
        update_max_ulp(k_max_ulp, out_k[i], out_s[i]);
#if KEISAN_BENCH_WITH_XSIMD
        update_max_diff(x_max_diff, static_cast<double>(out_x[i]), sv);
        update_max_ulp(x_max_ulp, out_x[i], out_s[i]);
#endif
#if KEISAN_BENCH_WITH_SLEEF
        update_max_diff(sl_max_diff, static_cast<double>(out_sl[i]), sv);
        update_max_ulp(sl_max_ulp, out_sl[i], out_s[i]);
#endif
    }

    rows.push_back(make_row(group, name, type_label, n, std_ms, k_ms,
                            KEISAN_BENCH_WITH_XSIMD == 1, x_ms, spread,
                            k_max_diff, x_max_diff, k_max_ulp, x_max_ulp,
                            KEISAN_BENCH_WITH_SLEEF == 1, sl_ms, sl_max_diff, sl_max_ulp));
}

template<typename T>
void bench_sincos(
    std::vector<BenchRow>& rows,
    const std::string& type_label,
    std::size_t n
) {
    std::mt19937_64 rng(777);
    std::uniform_real_distribution<double> dist(-100.0, 100.0);
    keisan::aligned_vector<T> x(n), ks(n), kc(n), ss(n), sc(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = static_cast<T>(dist(rng));
    }
#if KEISAN_BENCH_WITH_XSIMD
    XsimdVec<T> xs(n), xc(n);
#endif
#if KEISAN_BENCH_WITH_SLEEF
    keisan::aligned_vector<T> sls(n), slc(n);
#endif

    auto run_std = [&]() {
        const T* xp = x.data();
        T* sp = ss.data();
        T* cp = sc.data();
        for (std::size_t i = 0; i < n; ++i) {
            sp[i] = std::sin(xp[i]);
            cp[i] = std::cos(xp[i]);
        }
        g_sink = static_cast<double>(sp[n / 2] + cp[n / 2]);
    };
    auto run_keisan = [&]() {
        keisan::sincos(x, ks, kc);
        g_sink = static_cast<double>(ks[n / 2] + kc[n / 2]);
    };
    auto run_xsimd = [&]() {
#if KEISAN_BENCH_WITH_XSIMD
        using batch = xsimd::batch<T>;
        constexpr std::size_t W = batch::size;
        const std::size_t vec_n = n - (n % W);
        const T* xp = x.data();
        T* sp = xs.data();
        T* cp = xc.data();
        for (std::size_t i = 0; i < vec_n; i += W) {
            const std::pair<batch, batch> res = xsimd::sincos(batch::load_aligned(xp + i));
            res.first.store_aligned(sp + i);
            res.second.store_aligned(cp + i);
        }
        for (std::size_t i = vec_n; i < n; ++i) {
            sp[i] = std::sin(xp[i]);
            cp[i] = std::cos(xp[i]);
        }
        g_sink = static_cast<double>(sp[n / 2] + cp[n / 2]);
#endif
    };
    auto run_sleef = [&]() {
#if KEISAN_BENCH_WITH_SLEEF
        using Tr = SleefVecTraits<T>;
        constexpr std::size_t W = Tr::width;
        const std::size_t vec_n = n - (n % W);
        const T* xp = x.data();
        T* sp = sls.data();
        T* cp = slc.data();
        for (std::size_t i = 0; i < vec_n; i += W) {
            const auto res = Tr::sincos_u10(Tr::load(xp + i));
            Tr::store(sp + i, res.x);
            Tr::store(cp + i, res.y);
        }
        for (std::size_t i = vec_n; i < n; ++i) {
            sp[i] = std::sin(xp[i]);
            cp[i] = std::cos(xp[i]);
        }
        g_sink = static_cast<double>(sp[n / 2] + cp[n / 2]);
#endif
    };

    double std_ms = 0.0, k_ms = 0.0, x_ms = 0.0, sl_ms = 0.0, spread = 0.0;
    measure_interleaved_4way_ms(run_std, run_keisan, run_xsimd, run_sleef,
                                KEISAN_BENCH_WITH_SLEEF == 1, kWarmups, kRuns,
                                std_ms, k_ms, x_ms, sl_ms, spread);

    double k_max_diff = 0.0, x_max_diff = 0.0, sl_max_diff = 0.0;
    std::uint64_t k_max_ulp = 0, x_max_ulp = 0, sl_max_ulp = 0;
    for (std::size_t i = 0; i < n; ++i) {
        update_max_diff(k_max_diff, static_cast<double>(ks[i]), static_cast<double>(ss[i]));
        update_max_diff(k_max_diff, static_cast<double>(kc[i]), static_cast<double>(sc[i]));
        update_max_ulp(k_max_ulp, ks[i], ss[i]);
        update_max_ulp(k_max_ulp, kc[i], sc[i]);
#if KEISAN_BENCH_WITH_XSIMD
        update_max_diff(x_max_diff, static_cast<double>(xs[i]), static_cast<double>(ss[i]));
        update_max_diff(x_max_diff, static_cast<double>(xc[i]), static_cast<double>(sc[i]));
        update_max_ulp(x_max_ulp, xs[i], ss[i]);
        update_max_ulp(x_max_ulp, xc[i], sc[i]);
#endif
#if KEISAN_BENCH_WITH_SLEEF
        update_max_diff(sl_max_diff, static_cast<double>(sls[i]), static_cast<double>(ss[i]));
        update_max_diff(sl_max_diff, static_cast<double>(slc[i]), static_cast<double>(sc[i]));
        update_max_ulp(sl_max_ulp, sls[i], ss[i]);
        update_max_ulp(sl_max_ulp, slc[i], sc[i]);
#endif
    }

    rows.push_back(make_row("Wave 1", "sincos", type_label, n, std_ms, k_ms,
                            KEISAN_BENCH_WITH_XSIMD == 1, x_ms, spread,
                            k_max_diff, x_max_diff, k_max_ulp, x_max_ulp,
                            KEISAN_BENCH_WITH_SLEEF == 1, sl_ms, sl_max_diff, sl_max_ulp));
}

template<typename T>
void bench_fused(
    std::vector<BenchRow>& rows,
    const std::string& type_label,
    std::size_t n
) {
    using namespace keisan::ops;
    std::mt19937_64 rng(999);
    std::uniform_real_distribution<double> dist(-3.0, 3.0);
    keisan::aligned_vector<T> x(n), y(n), z(n), ok(n), os(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = static_cast<T>(dist(rng));
        y[i] = static_cast<T>(dist(rng) * 10.0);
        z[i] = static_cast<T>(dist(rng));
    }
#if KEISAN_BENCH_WITH_XSIMD
    XsimdVec<T> ox(n);
#endif
#if KEISAN_BENCH_WITH_SLEEF
    keisan::aligned_vector<T> osl(n);
#endif

    auto run_std = [&]() {
        const T* xp = x.data();
        const T* yp = y.data();
        const T* zp = z.data();
        T* op = os.data();
        for (std::size_t i = 0; i < n; ++i) {
            op[i] = T{2} * std::exp(xp[i]) + T{0.5} * std::sin(yp[i]) - std::tanh(zp[i]);
        }
        g_sink = static_cast<double>(op[n / 2]);
    };
    auto run_keisan = [&]() {
        keisan::assign(ok, T{2} * keisan::exp(x) + T{0.5} * keisan::sin(y) - keisan::tanh(z));
        g_sink = static_cast<double>(ok[n / 2]);
    };
    auto run_xsimd = [&]() {
#if KEISAN_BENCH_WITH_XSIMD
        using batch = xsimd::batch<T>;
        constexpr std::size_t W = batch::size;
        const std::size_t vec_n = n - (n % W);
        const batch c2(T{2});
        const batch c05(T{0.5});
        const T* xp = x.data();
        const T* yp = y.data();
        const T* zp = z.data();
        T* op = ox.data();
        for (std::size_t i = 0; i < vec_n; i += W) {
            const batch vx = batch::load_aligned(xp + i);
            const batch vy = batch::load_aligned(yp + i);
            const batch vz = batch::load_aligned(zp + i);
            const batch r = xsimd::fma(c05, xsimd::sin(vy), xsimd::fma(c2, xsimd::exp(vx), -xsimd::tanh(vz)));
            r.store_aligned(op + i);
        }
        for (std::size_t i = vec_n; i < n; ++i) {
            op[i] = T{2} * std::exp(xp[i]) + T{0.5} * std::sin(yp[i]) - std::tanh(zp[i]);
        }
        g_sink = static_cast<double>(op[n / 2]);
#endif
    };
    auto run_sleef = [&]() {
#if KEISAN_BENCH_WITH_SLEEF
        using Tr = SleefVecTraits<T>;
        constexpr std::size_t W = Tr::width;
        const std::size_t vec_n = n - (n % W);
        const auto c2 = Tr::set1(T{2});
        const auto c05 = Tr::set1(T{0.5});
        const T* xp = x.data();
        const T* yp = y.data();
        const T* zp = z.data();
        T* op = osl.data();
        for (std::size_t i = 0; i < vec_n; i += W) {
            const auto vx = Tr::load(xp + i);
            const auto vy = Tr::load(yp + i);
            const auto vz = Tr::load(zp + i);
            if constexpr (std::is_same_v<T, float>) {
                const auto r = Tr::fmadd(c05, K_SLEEF_F(sin, u10)(vy),
                                         Tr::fmadd(c2, K_SLEEF_F(exp, u10)(vx), Tr::neg(K_SLEEF_F(tanh, u10)(vz))));
                Tr::store(op + i, r);
            } else {
                const auto r = Tr::fmadd(c05, K_SLEEF_D(sin, u10)(vy),
                                         Tr::fmadd(c2, K_SLEEF_D(exp, u10)(vx), Tr::neg(K_SLEEF_D(tanh, u10)(vz))));
                Tr::store(op + i, r);
            }
        }
        for (std::size_t i = vec_n; i < n; ++i) {
            op[i] = T{2} * std::exp(xp[i]) + T{0.5} * std::sin(yp[i]) - std::tanh(zp[i]);
        }
        g_sink = static_cast<double>(op[n / 2]);
#endif
    };

    double std_ms = 0.0, k_ms = 0.0, x_ms = 0.0, sl_ms = 0.0, spread = 0.0;
    measure_interleaved_4way_ms(run_std, run_keisan, run_xsimd, run_sleef,
                                KEISAN_BENCH_WITH_SLEEF == 1, kWarmups, kRuns,
                                std_ms, k_ms, x_ms, sl_ms, spread);

    double k_max_diff = 0.0, x_max_diff = 0.0, sl_max_diff = 0.0;
    std::uint64_t k_max_ulp = 0, x_max_ulp = 0, sl_max_ulp = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double sv = static_cast<double>(os[i]);
        update_max_diff(k_max_diff, static_cast<double>(ok[i]), sv);
        update_max_ulp(k_max_ulp, ok[i], os[i]);
#if KEISAN_BENCH_WITH_XSIMD
        update_max_diff(x_max_diff, static_cast<double>(ox[i]), sv);
        update_max_ulp(x_max_ulp, ox[i], os[i]);
#endif
#if KEISAN_BENCH_WITH_SLEEF
        update_max_diff(sl_max_diff, static_cast<double>(osl[i]), sv);
        update_max_ulp(sl_max_ulp, osl[i], os[i]);
#endif
    }

    rows.push_back(make_row("Fused", "2*exp+0.5*sin-tanh", type_label, n, std_ms, k_ms,
                            KEISAN_BENCH_WITH_XSIMD == 1, x_ms, spread,
                            k_max_diff, x_max_diff, k_max_ulp, x_max_ulp,
                            KEISAN_BENCH_WITH_SLEEF == 1, sl_ms, sl_max_diff, sl_max_ulp));
}

template<typename T>
void run_suite_for_type(std::vector<BenchRow>& rows, const std::string& label, std::size_t n) {
#if KEISAN_BENCH_WITH_XSIMD
#define K_XS_UNARY(fn) [](const auto& v) { return xsimd::fn(v); }
#define K_XS_BINARY(fn) [](const auto& a, const auto& b) { return xsimd::fn(a, b); }
#else
#define K_XS_UNARY(fn) nullptr
#define K_XS_BINARY(fn) nullptr
#endif
#if KEISAN_BENCH_WITH_SLEEF
#define K_SL_UNARY(fn, acc) [](auto v) { if constexpr (std::is_same_v<T, float>) return K_SLEEF_F(fn, acc)(v); else return K_SLEEF_D(fn, acc)(v); }
#define K_SL_BINARY(fn, acc) [](auto a, auto b) { if constexpr (std::is_same_v<T, float>) return K_SLEEF_F(fn, acc)(a, b); else return K_SLEEF_D(fn, acc)(a, b); }
#define K_SL_BINARY_RAW(fn) [](auto a, auto b) { if constexpr (std::is_same_v<T, float>) return K_SLEEF_RAW_F(fn)(a, b); else return K_SLEEF_RAW_D(fn)(a, b); }
#else
#define K_SL_UNARY(fn, acc) nullptr
#define K_SL_BINARY(fn, acc) nullptr
#define K_SL_BINARY_RAW(fn) nullptr
#endif
    // Wave 1
    bench_unary<T>(rows, "Wave 1", "exp", label, n, T{-20}, T{20}, 1,
                   [](const auto& v) { return keisan::exp(v); },
                   K_XS_UNARY(exp),
                   K_SL_UNARY(exp, u10),
                   [](T x) { return std::exp(x); });
    bench_unary<T>(rows, "Wave 1", "exp2", label, n, T{-20}, T{20}, 2,
                   [](const auto& v) { return keisan::exp2(v); },
                   K_XS_UNARY(exp2),
                   K_SL_UNARY(exp2, u10),
                   [](T x) { return std::exp2(x); });
    bench_unary<T>(rows, "Wave 1", "log", label, n, T{0.001}, T{1000}, 3,
                   [](const auto& v) { return keisan::log(v); },
                   K_XS_UNARY(log),
                   K_SL_UNARY(log, u10),
                   [](T x) { return std::log(x); });
    bench_unary<T>(rows, "Wave 1", "log2", label, n, T{0.001}, T{1000}, 4,
                   [](const auto& v) { return keisan::log2(v); },
                   K_XS_UNARY(log2),
                   K_SL_UNARY(log2, u10),
                   [](T x) { return std::log2(x); });
    bench_unary<T>(rows, "Wave 1", "sin", label, n, T{-100}, T{100}, 5,
                   [](const auto& v) { return keisan::sin(v); },
                   K_XS_UNARY(sin),
                   K_SL_UNARY(sin, u10),
                   [](T x) { return std::sin(x); });
    bench_unary<T>(rows, "Wave 1", "cos", label, n, T{-100}, T{100}, 6,
                   [](const auto& v) { return keisan::cos(v); },
                   K_XS_UNARY(cos),
                   K_SL_UNARY(cos, u10),
                   [](T x) { return std::cos(x); });
    bench_sincos<T>(rows, label, n);
    bench_unary<T>(rows, "Wave 1", "tanh", label, n, T{-5}, T{5}, 7,
                   [](const auto& v) { return keisan::tanh(v); },
                   K_XS_UNARY(tanh),
                   K_SL_UNARY(tanh, u10),
                   [](T x) { return std::tanh(x); });
    bench_unary<T>(rows, "Wave 1", "expm1", label, n, T{-10}, T{10}, 8,
                   [](const auto& v) { return keisan::expm1(v); },
                   K_XS_UNARY(expm1),
                   K_SL_UNARY(expm1, u10),
                   [](T x) { return std::expm1(x); });
    bench_unary<T>(rows, "Wave 1", "log1p", label, n, T{-0.9}, T{100}, 9,
                   [](const auto& v) { return keisan::log1p(v); },
                   K_XS_UNARY(log1p),
                   K_SL_UNARY(log1p, u10),
                   [](T x) { return std::log1p(x); });
    bench_binary<T>(rows, "Wave 1", "copysign", label, n, T{-100}, T{100}, T{-100}, T{100}, 10,
                    [](const auto& a, const auto& b) { return keisan::copysign(a, b); },
                    K_XS_BINARY(copysign),
                    K_SL_BINARY_RAW(copysign),
                    [](T a, T b) { return std::copysign(a, b); });

    // Wave 2
    bench_binary<T>(rows, "Wave 2", "pow", label, n, T{0.1}, T{10}, T{-3}, T{3}, 11,
                    [](const auto& a, const auto& b) { return keisan::pow(a, b); },
                    K_XS_BINARY(pow),
                    K_SL_BINARY(pow, u10),
                    [](T a, T b) { return std::pow(a, b); });
    bench_unary<T>(rows, "Wave 2", "tan", label, n, T{-100}, T{100}, 12,
                   [](const auto& v) { return keisan::tan(v); },
                   K_XS_UNARY(tan),
                   K_SL_UNARY(tan, u10),
                   [](T x) { return std::tan(x); });
    bench_unary<T>(rows, "Wave 2", "asin", label, n, T{-0.99}, T{0.99}, 13,
                   [](const auto& v) { return keisan::asin(v); },
                   K_XS_UNARY(asin),
                   K_SL_UNARY(asin, u10),
                   [](T x) { return std::asin(x); });
    bench_unary<T>(rows, "Wave 2", "acos", label, n, T{-0.99}, T{0.99}, 14,
                   [](const auto& v) { return keisan::acos(v); },
                   K_XS_UNARY(acos),
                   K_SL_UNARY(acos, u10),
                   [](T x) { return std::acos(x); });
    bench_unary<T>(rows, "Wave 2", "atan", label, n, T{-100}, T{100}, 15,
                   [](const auto& v) { return keisan::atan(v); },
                   K_XS_UNARY(atan),
                   K_SL_UNARY(atan, u10),
                   [](T x) { return std::atan(x); });
    bench_binary<T>(rows, "Wave 2", "atan2", label, n, T{-100}, T{100}, T{-100}, T{100}, 16,
                    [](const auto& a, const auto& b) { return keisan::atan2(a, b); },
                    K_XS_BINARY(atan2),
                    K_SL_BINARY(atan2, u10),
                    [](T a, T b) { return std::atan2(a, b); });
    bench_unary<T>(rows, "Wave 2", "sinh", label, n, T{-10}, T{10}, 17,
                   [](const auto& v) { return keisan::sinh(v); },
                   K_XS_UNARY(sinh),
                   K_SL_UNARY(sinh, u10),
                   [](T x) { return std::sinh(x); });
    bench_unary<T>(rows, "Wave 2", "cosh", label, n, T{-10}, T{10}, 18,
                   [](const auto& v) { return keisan::cosh(v); },
                   K_XS_UNARY(cosh),
                   K_SL_UNARY(cosh, u10),
                   [](T x) { return std::cosh(x); });

    // Wave 3
    bench_unary<T>(rows, "Wave 3", "erf", label, n, T{-4}, T{4}, 19,
                   [](const auto& v) { return keisan::erf(v); },
                   K_XS_UNARY(erf),
                   K_SL_UNARY(erf, u10),
                   [](T x) { return std::erf(x); });
    bench_unary<T>(rows, "Wave 3", "erfc", label, n, T{-4}, T{8}, 20,
                   [](const auto& v) { return keisan::erfc(v); },
                   K_XS_UNARY(erfc),
                   K_SL_UNARY(erfc, u15),
                   [](T x) { return std::erfc(x); });
    bench_unary<T>(rows, "Wave 3", "lgamma", label, n, T{0.2}, T{25}, 21,
                   [](const auto& v) { return keisan::lgamma(v); },
                   K_XS_UNARY(lgamma),
                   K_SL_UNARY(lgamma, u10),
                   [](T x) { return std::lgamma(x); });
    bench_unary<T>(rows, "Wave 3", "tgamma", label, n, T{0.2}, T{25}, 22,
                   [](const auto& v) { return keisan::tgamma(v); },
                   K_XS_UNARY(tgamma),
                   K_SL_UNARY(tgamma, u10),
                   [](T x) { return std::tgamma(x); });

#undef K_XS_UNARY
#undef K_XS_BINARY
#undef K_SL_UNARY
#undef K_SL_BINARY
#undef K_SL_BINARY_RAW
    // Fused AST
    bench_fused<T>(rows, label, n);
}

void bench_complex(std::vector<BenchRow>& rows, std::size_t n) {
    using namespace keisan::ops;
    using C = std::complex<double>;
    std::mt19937_64 rng(2026);
    std::uniform_real_distribution<double> dist(-10.0, 10.0);
    keisan::aligned_vector<C> a(n), b(n), ok(n), os(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = {dist(rng), dist(rng)};
        b[i] = {dist(rng), dist(rng)};
    }
#if KEISAN_BENCH_WITH_XSIMD
    XsimdVec<C> ox(n);
#endif

    auto run_std = [&]() {
        const C* ap = a.data();
        const C* bp = b.data();
        C* op = os.data();
        for (std::size_t i = 0; i < n; ++i) {
            op[i] = ap[i] * bp[i] + std::conj(ap[i]);
        }
        g_sink = op[n / 2].real();
    };
    auto run_keisan = [&]() {
        keisan::assign(ok, a * b + keisan::conj(a));
        g_sink = ok[n / 2].real();
    };
    auto run_xsimd = [&]() {
#if KEISAN_BENCH_WITH_XSIMD
        using cbatch = xsimd::batch<C>;
        constexpr std::size_t W = cbatch::size;
        const std::size_t vec_n = n - (n % W);
        const C* ap = a.data();
        const C* bp = b.data();
        C* op = ox.data();
        for (std::size_t i = 0; i < vec_n; i += W) {
            const cbatch va = cbatch::load_aligned(ap + i);
            const cbatch vb = cbatch::load_aligned(bp + i);
            const cbatch r = va * vb + xsimd::conj(va);
            r.store_aligned(op + i);
        }
        for (std::size_t i = vec_n; i < n; ++i) {
            op[i] = ap[i] * bp[i] + std::conj(ap[i]);
        }
        g_sink = op[n / 2].real();
#endif
    };

    double std_ms = 0.0, k_ms = 0.0, x_ms = 0.0, sl_ms = 0.0, spread = 0.0;
    measure_interleaved_4way_ms(run_std, run_keisan, run_xsimd, []() {},
                                false, kWarmups, kRuns,
                                std_ms, k_ms, x_ms, sl_ms, spread);

    double k_max_diff = 0.0;
    double x_max_diff = 0.0;
    std::uint64_t k_max_ulp = 0;
    std::uint64_t x_max_ulp = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dk = std::abs(ok[i] - os[i]);
        if (std::isnan(dk) || dk > k_max_diff) k_max_diff = dk;
        update_max_ulp(k_max_ulp, ok[i].real(), os[i].real());
        update_max_ulp(k_max_ulp, ok[i].imag(), os[i].imag());
#if KEISAN_BENCH_WITH_XSIMD
        const double dx = std::abs(ox[i] - os[i]);
        if (std::isnan(dx) || dx > x_max_diff) x_max_diff = dx;
        update_max_ulp(x_max_ulp, ox[i].real(), os[i].real());
        update_max_ulp(x_max_ulp, ox[i].imag(), os[i].imag());
#endif
    }

    rows.push_back(make_row("Complex", "a*b+conj(a)", "c64", n, std_ms, k_ms,
                            KEISAN_BENCH_WITH_XSIMD == 1, x_ms, spread,
                            k_max_diff, x_max_diff, k_max_ulp, x_max_ulp));
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::pair<std::string, std::size_t>> tiers;
    bool custom_size = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--quick") {
            tiers.emplace_back("l2", 1u << 14); // 16,384 elements
            custom_size = true;
        } else if (arg == "--stream-only") {
            tiers.emplace_back("stream", 1u << 19); // 524,288 elements
            custom_size = true;
        } else if (arg == "--size" && i + 1 < argc) {
            const std::size_t sz = static_cast<std::size_t>(std::stoull(argv[++i]));
            tiers.emplace_back(sz <= 65536 ? "l2" : "stream", sz);
            custom_size = true;
        }
    }
    if (!custom_size) {
        tiers.emplace_back("l2", 1u << 14);     // 16,384 elements (64 KiB f32 / 128 KiB f64 — L2-resident compute)
        tiers.emplace_back("stream", 1u << 19); // 524,288 elements (2 MiB f32 / 4 MiB f64 — streaming)
    }

    std::vector<BenchRow> rows;
    for (const auto& [tier_name, n] : tiers) {
        g_current_tier = tier_name;
        run_suite_for_type<float>(rows, "float", n);
        run_suite_for_type<double>(rows, "double", n);
        bench_complex(rows, n);
    }

    std::string sizes_meta;
    for (std::size_t i = 0; i < tiers.size(); ++i) {
        if (i > 0) sizes_meta += ";";
        sizes_meta += tiers[i].first + ":" + std::to_string(tiers[i].second);
    }

    std::cout << "# meta: n=" << tiers.back().second
              << " sizes=" << sizes_meta
              << " runs=" << kRuns
              << " warmups=" << kWarmups
              << " git_rev="
#ifdef KEISAN_GIT_REV
              << KEISAN_GIT_REV
#else
              << "unknown"
#endif
              << " fma=" << KEISAN_MATH_HAS_FMA
              << " f32_width=" << keisan::simd::SimdVec<float>::width
              << " f64_width=" << keisan::simd::SimdVec<double>::width
              << " xsimd=" << KEISAN_BENCH_WITH_XSIMD
#if KEISAN_BENCH_WITH_XSIMD
              << " xsimd_version=" << XSIMD_VERSION_MAJOR << "." << XSIMD_VERSION_MINOR << "." << XSIMD_VERSION_PATCH
              << " xsimd_arch=" << xsimd::default_arch::name()
              << " x_f32_width=" << xsimd::batch<float>::size
              << " x_f64_width=" << xsimd::batch<double>::size
              << " x_c64_width=" << xsimd::batch<std::complex<double>>::size
              << " xsimd_notes=default_xsimd_accuracy;fused_uses_explicit_xsimd_fma;64B_aligned_all"
#else
              << " xsimd_version=none"
#endif
              << " sleef=" << KEISAN_BENCH_WITH_SLEEF
#if KEISAN_BENCH_WITH_SLEEF
              << " sleef_version=3.9.0"
              << " sleef_arch=" << K_SLEEF_ARCH_NAME
              << " sl_f32_width=" << SleefVecTraits<float>::width
              << " sl_f64_width=" << SleefVecTraits<double>::width
              << " sleef_notes=u10_variants;erfc_u15;64B_aligned_all"
#else
              << " sleef_version=none"
#endif
              << " isa="
#if defined(__AVX512F__)
              << "avx512f"
#elif defined(__AVX2__)
              << "avx2"
#elif defined(__SSE2__)
              << "sse2"
#elif defined(KEISAN_HAS_NEON)
              << "neon"
#else
              << "scalar"
#endif
              << " compiler="
#if defined(__clang__)
              << "clang-" << __clang_major__ << "." << __clang_minor__
#elif defined(__GNUC__)
              << "gcc-" << __GNUC__ << "." << __GNUC_MINOR__
#else
              << "unknown"
#endif
              << " fast_math="
#if defined(__FAST_MATH__)
              << "1"
#else
              << "0"
#endif
              << " perf_pmu=" << (perf_group().available() ? 1 : 0)
              << " flags=O3_fno-fast-math_ffp-contract-off_same_tu"
              << '\n';

    std::cout << "tier,group,name,type,n,std_ms,keisan_ms,xsimd_ms,std_melem_s,keisan_melem_s,xsimd_melem_s,vs_std,vs_xsimd,spread_pct,iqr_pct,k_max_abs_diff,x_max_abs_diff,k_max_ulp,x_max_ulp,std_cy_per_el,keisan_cy_per_el,xsimd_cy_per_el,std_hw_cycles,keisan_hw_cycles,xsimd_hw_cycles,std_hw_insns,keisan_hw_insns,xsimd_hw_insns,std_cpi,keisan_cpi,xsimd_cpi"
#if KEISAN_BENCH_WITH_SLEEF
              << ",sleef_ms,sleef_melem_s,vs_sleef,sl_max_abs_diff,sl_max_ulp,sleef_cy_per_el,sleef_hw_cycles,sleef_hw_insns,sleef_cpi"
#endif
              << "\n";
    auto fmt_cpi = [](std::uint64_t cyc, std::uint64_t ins) {
        return (ins > 0) ? (static_cast<double>(cyc) / static_cast<double>(ins)) : 0.0;
    };
    for (const auto& r : rows) {
        std::cout << r.tier << ',' << r.group << ',' << r.name << ',' << r.type << ',' << r.n << ','
                  << std::fixed << std::setprecision(4) << r.std_ms << ',' << r.keisan_ms << ',';
        if (r.has_xsimd) {
            std::cout << r.xsimd_ms << ',';
        } else {
            std::cout << "N/A,";
        }
        std::cout << std::setprecision(2) << r.std_melem_s << ',' << r.keisan_melem_s << ',';
        if (r.has_xsimd) {
            std::cout << r.xsimd_melem_s << ',';
        } else {
            std::cout << "N/A,";
        }
        std::cout << std::setprecision(3) << r.vs_std << ',';
        if (r.has_xsimd) {
            std::cout << r.vs_xsimd << ',';
        } else {
            std::cout << "N/A,";
        }
        std::cout << std::setprecision(1) << r.spread_pct << ',' << r.iqr_pct << ','
                  << std::scientific << std::setprecision(2) << r.k_max_abs_diff << ',';
        if (r.has_xsimd) {
            std::cout << r.x_max_abs_diff << ',';
        } else {
            std::cout << "N/A,";
        }
        std::cout << r.k_max_ulp << ',';
        if (r.has_xsimd) {
            std::cout << r.x_max_ulp << ',';
        } else {
            std::cout << "N/A,";
        }
        std::cout << std::fixed << std::setprecision(2)
                  << r.std_cy_per_el << ',' << r.keisan_cy_per_el << ',';
        if (r.has_xsimd) {
            std::cout << r.xsimd_cy_per_el << ',';
        } else {
            std::cout << "N/A,";
        }
        if (r.std_hw_insns > 0 && r.keisan_hw_insns > 0) {
            std::cout << r.std_hw_cycles << ',' << r.keisan_hw_cycles << ',';
            if (r.has_xsimd && r.xsimd_hw_insns > 0) {
                std::cout << r.xsimd_hw_cycles << ',';
            } else {
                std::cout << "N/A,";
            }
            std::cout << r.std_hw_insns << ',' << r.keisan_hw_insns << ',';
            if (r.has_xsimd && r.xsimd_hw_insns > 0) {
                std::cout << r.xsimd_hw_insns << ',';
            } else {
                std::cout << "N/A,";
            }
            std::cout << std::fixed << std::setprecision(3)
                      << fmt_cpi(r.std_hw_cycles, r.std_hw_insns) << ','
                      << fmt_cpi(r.keisan_hw_cycles, r.keisan_hw_insns) << ',';
            if (r.has_xsimd && r.xsimd_hw_insns > 0) {
                std::cout << fmt_cpi(r.xsimd_hw_cycles, r.xsimd_hw_insns);
            } else {
                std::cout << "N/A";
            }
        } else {
            std::cout << "N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A";
        }
#if KEISAN_BENCH_WITH_SLEEF
        if (r.has_sleef) {
            std::cout << ',' << std::fixed << std::setprecision(4) << r.sleef_ms
                      << ',' << std::setprecision(2) << r.sleef_melem_s
                      << ',' << std::setprecision(3) << r.vs_sleef
                      << ',' << std::scientific << std::setprecision(2) << r.sl_max_abs_diff
                      << ',' << r.sl_max_ulp
                      << ',' << std::fixed << std::setprecision(2) << r.sleef_cy_per_el;
            if (r.sleef_hw_insns > 0) {
                std::cout << ',' << r.sleef_hw_cycles
                          << ',' << r.sleef_hw_insns
                          << ',' << std::setprecision(3) << fmt_cpi(r.sleef_hw_cycles, r.sleef_hw_insns);
            } else {
                std::cout << ",N/A,N/A,N/A";
            }
        } else {
            std::cout << ",N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A";
        }
#endif
        std::cout << '\n';
    }
    return 0;
}
