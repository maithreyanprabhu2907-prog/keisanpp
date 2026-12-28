#include "fuzz_common.hpp"
#include <keisan/keisan.hpp>

#include <cstdint>
#include <exception>
#include <span>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    using namespace keisan;
    FuzzedDataProvider fdp(data, size);

    constexpr std::size_t kMaxN = 256;
    constexpr std::size_t kBufLen = 512;

    const std::size_t n = fdp.ConsumeIntegralInRange<std::size_t>(0, kMaxN);
    const std::size_t dst_off = fdp.ConsumeIntegralInRange<std::size_t>(0, kBufLen - n);
    const std::size_t src1_off = fdp.ConsumeIntegralInRange<std::size_t>(0, kBufLen - n);
    const std::size_t src2_off = fdp.ConsumeIntegralInRange<std::size_t>(0, kBufLen - n);

    keisan::aligned_vector<double> buf(kBufLen, 1.0);
    for (std::size_t i = 0; i < kBufLen && fdp.remaining_bytes() >= sizeof(float); ++i) {
        buf[i] = static_cast<double>(fdp.ConsumeFloatingPointInRange<float>(-100.0f, 100.0f));
    }

    std::span<double> dst(buf.data() + dst_off, n);
    std::span<const double> s1(buf.data() + src1_off, n);
    std::span<const double> s2(buf.data() + src2_off, n);

    keisan::WorkspaceArena arena(16384);

    try {
        const int mode = fdp.ConsumeIntegralInRange<int>(0, 7);
        switch (mode) {
            case 0:
                keisan::assign(dst, s1 + 2.0 * s2);
                break;
            case 1:
                keisan::assign(dst, s1 * s2 - 0.5 * s1, arena);
                break;
            case 2:
                keisan::assign_parallel(dst, s1 + s2);
                break;
            case 3:
                keisan::assign_stream(dst, s1 - s2);
                break;
            case 4: {
                // Exercise OwnedVecLeaf via rvalue std::vector
                std::vector<double> owned(n, 3.0);
                keisan::assign(dst, std::move(owned) + s1);
                break;
            }
            case 5: {
                // StridedSpan destination with overlapping source
                const std::size_t stride = fdp.ConsumeIntegralInRange<std::size_t>(1, 3);
                const std::size_t strided_n = n / stride;
                keisan::StridedSpan<double> sd(dst.empty() ? nullptr : dst.data(), strided_n, stride);
                std::span<const double> s_sub(s1.data(), strided_n);
                keisan::assign(sd, s_sub + 1.0, arena);
                break;
            }
            case 6: {
                // Explicit keisan::noalias(dst) on disjoint contiguous destination
                keisan::aligned_vector<double> out_na(n, 0.0);
                keisan::aligned_vector<double> out_ck(n, 0.0);
                std::span<double> dst_na(out_na.data(), n);
                std::span<double> dst_ck(out_ck.data(), n);
                keisan::noalias(dst_na) <<= s1 + 2.0 * s2;
                keisan::assign(dst_ck, s1 + 2.0 * s2);
                for (std::size_t i = 0; i < n; ++i) {
                    if (out_na[i] != out_ck[i]) {
                        fuzz_fail("noalias 1D assign diverged from checked assign");
                    }
                }
                break;
            }
            case 7: {
                // Explicit keisan::noalias on disjoint StridedSpan destination
                const std::size_t stride = fdp.ConsumeIntegralInRange<std::size_t>(1, 3);
                const std::size_t strided_n = n / stride;
                keisan::aligned_vector<double> out_na(n, 0.0);
                keisan::aligned_vector<double> out_ck(n, 0.0);
                keisan::StridedSpan<double> sd_na(strided_n == 0 ? nullptr : out_na.data(), strided_n, stride);
                keisan::StridedSpan<double> sd_ck(strided_n == 0 ? nullptr : out_ck.data(), strided_n, stride);
                std::span<const double> s_sub(s1.data(), strided_n);
                keisan::noalias(sd_na) <<= s_sub * 0.5 - 1.0;
                keisan::assign(sd_ck, s_sub * 0.5 - 1.0);
                for (std::size_t i = 0; i < strided_n; ++i) {
                    if (out_na[i * stride] != out_ck[i * stride]) {
                        fuzz_fail("noalias StridedSpan assign diverged from checked assign");
                    }
                }
                break;
            }
        }

        // Occasionally test mismatched sizes to verify validation throws cleanly
        if (fdp.ConsumeBool() && n > 0) {
            std::span<const double> bad_s(s1.data(), n - 1);
            keisan::assign(dst, bad_s);
        }
    } catch (const std::exception&) {
        // Expected validation errors
    }

    return 0;
}
