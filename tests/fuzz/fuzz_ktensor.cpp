#include "fuzz_common.hpp"
#include <keisan/keisan.hpp>

#include <cstdint>
#include <exception>
#include <span>
#include <vector>

namespace {

template <std::size_t N>
void fuzz_batched_soa(FuzzedDataProvider& fdp) {
    const std::size_t batch = fdp.ConsumeIntegralInRange<std::size_t>(1, 8);
    std::vector<double> A(N * N * batch, 0.0);
    std::vector<double> b(N * batch, 0.0);
    std::vector<double> x(N * batch, 0.0);

    for (std::size_t i = 0; i < A.size() && fdp.remaining_bytes() > 0; ++i) {
        A[i] = fdp.ConsumeFloatingPointInRange<double>(-10.0, 10.0);
    }
    for (std::size_t i = 0; i < b.size() && fdp.remaining_bytes() > 0; ++i) {
        b[i] = fdp.ConsumeFloatingPointInRange<double>(-10.0, 10.0);
    }

    keisan::SoaBatchView<const double, N * N> Av(std::span<const double>(A), batch);
    keisan::SoaBatchView<const double, N> bv(std::span<const double>(b), batch);
    keisan::SoaBatchView<double, N> xv(std::span<double>(x), batch);

    using Ws = keisan::SoaLuWorkspace<N, double, std::size_t>;
    const std::size_t req = Ws::required_bytes(batch);
    std::vector<std::uint64_t> backing((req + sizeof(std::uint64_t) - 1) / sizeof(std::uint64_t), 0);
    std::span<std::byte> arena(reinterpret_cast<std::byte*>(backing.data()), req);

    Ws ws(arena, batch);
    auto lu_res = keisan::try_lu_factor_batched_soa<N, double, std::size_t>(Av, ws);
    if (lu_res.ok) {
        keisan::lu_solve_batched_soa<N, double, std::size_t>(ws, bv, xv);
    }

    // Also test direct try_solve_batched_soa
    std::vector<double> A_copy = A;
    keisan::SoaBatchView<double, N * N> Av_mut(std::span<double>(A_copy), batch);
    auto solve_res = keisan::try_solve_batched_soa<N, double>(Av_mut, bv, xv);
    (void)solve_res;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    FuzzedDataProvider fdp(data, size);

    const int target = fdp.ConsumeIntegralInRange<int>(0, 3);
    try {
        if (target == 0) {
            // gather & scatter_add
            const std::size_t src_len = fdp.ConsumeIntegralInRange<std::size_t>(0, 64);
            const std::size_t count = fdp.ConsumeIntegralInRange<std::size_t>(0, 64);
            std::vector<double> src(src_len, 1.5);
            std::vector<double> dst(count, 0.0);
            std::vector<double> scratch(count, 0.0);
            std::vector<std::ptrdiff_t> indices(count, 0);
            for (std::size_t i = 0; i < count; ++i) {
                indices[i] = fdp.ConsumeIntegralInRange<std::ptrdiff_t>(
                    -1, static_cast<std::ptrdiff_t>(src_len) + 1);
            }
            if (fdp.ConsumeBool()) {
                keisan::gather(std::span<double>(dst), std::span<const double>(src),
                               std::span<const std::ptrdiff_t>(indices), std::span<double>(scratch));
            } else {
                std::vector<double> out(src_len, 0.0);
                std::vector<double> vals(count, 1.0);
                keisan::scatter_add(std::span<double>(out), std::span<const double>(vals),
                                    std::span<const std::ptrdiff_t>(indices), std::span<double>(scratch));
            }
        } else if (target == 1) {
            // contract_axis
            const std::size_t nx = fdp.ConsumeIntegralInRange<std::size_t>(1, 6);
            const std::size_t ny = fdp.ConsumeIntegralInRange<std::size_t>(1, 6);
            const std::size_t nz = fdp.ConsumeIntegralInRange<std::size_t>(1, 6);
            const int axis = fdp.ConsumeIntegralInRange<int>(0, 2);
            const std::size_t dim = (axis == 0) ? nx : (axis == 1 ? ny : nz);
            std::vector<double> op(dim * dim, 0.5);
            std::vector<double> in(nx * ny * nz, 1.0);
            std::vector<double> out(nx * ny * nz, 0.0);
            const bool aliased = fdp.ConsumeBool();
            double* out_ptr = aliased ? in.data() : out.data();
            if (axis == 0) {
                keisan::contract_axis<keisan::Axis::X>(op.data(), in.data(), out_ptr, nx, ny, nz);
            } else if (axis == 1) {
                keisan::contract_axis<keisan::Axis::Y>(op.data(), in.data(), out_ptr, nx, ny, nz);
            } else {
                keisan::contract_axis<keisan::Axis::Z>(op.data(), in.data(), out_ptr, nx, ny, nz);
            }
        } else if (target == 2) {
            // contract_axis_batched
            const std::size_t nx = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
            const std::size_t ny = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
            const std::size_t nz = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
            const std::size_t batch = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
            const int axis = fdp.ConsumeIntegralInRange<int>(0, 2);
            const std::size_t dim = (axis == 0) ? nx : (axis == 1 ? ny : nz);
            std::vector<double> op(dim * dim, 0.25);
            std::vector<double> in(nx * ny * nz * batch, 1.0);
            std::vector<double> out(nx * ny * nz * batch, 0.0);
            std::vector<double> scratch(nx * ny * nz, 0.0);
            if (axis == 0) {
                keisan::contract_axis_batched<keisan::Axis::X>(
                    op.data(), in.data(), out.data(), nx, ny, nz, batch, std::span<double>(scratch));
            } else if (axis == 1) {
                keisan::contract_axis_batched<keisan::Axis::Y>(
                    op.data(), in.data(), out.data(), nx, ny, nz, batch, std::span<double>(scratch));
            } else {
                keisan::contract_axis_batched<keisan::Axis::Z>(
                    op.data(), in.data(), out.data(), nx, ny, nz, batch, std::span<double>(scratch));
            }
        } else {
            // SoaLuWorkspace + try_lu_factor_batched_soa + try_solve_batched_soa
            const int n_sel = fdp.ConsumeIntegralInRange<int>(1, 4);
            switch (n_sel) {
                case 1: fuzz_batched_soa<1>(fdp); break;
                case 2: fuzz_batched_soa<2>(fdp); break;
                case 3: fuzz_batched_soa<3>(fdp); break;
                case 4: fuzz_batched_soa<4>(fdp); break;
            }
        }
    } catch (const std::exception&) {
        // Expected validation errors
    }

    return 0;
}
