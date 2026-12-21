#include "fuzz_common.hpp"
#include <keisan/keisan.hpp>

#include <cstdint>
#include <exception>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    FuzzedDataProvider fdp(data, size);

    const std::size_t cap_bytes = fdp.ConsumeIntegralInRange<std::size_t>(0, 16384);
    keisan::WorkspaceArena arena(cap_bytes);

    const int num_ops = fdp.ConsumeIntegralInRange<int>(1, 16);
    for (int op = 0; op < num_ops && fdp.remaining_bytes() > 0; ++op) {
        const int action = fdp.ConsumeIntegralInRange<int>(0, 4);
        try {
            if (action == 0) {
                const std::size_t count = fdp.ConsumeIntegralInRange<std::size_t>(0, 256);
                auto sp = arena.allocate<double>(count);
                for (std::size_t i = 0; i < sp.size(); ++i) {
                    sp[i] = static_cast<double>(i);
                }
            } else if (action == 1) {
                auto scope = arena.scope();
                const std::size_t c1 = fdp.ConsumeIntegralInRange<std::size_t>(0, 128);
                auto sp1 = arena.allocate<std::int32_t>(c1);
                for (std::size_t i = 0; i < sp1.size(); ++i) {
                    sp1[i] = static_cast<std::int32_t>(i);
                }
                {
                    auto inner = arena.scope();
                    const std::size_t c2 = fdp.ConsumeIntegralInRange<std::size_t>(0, 128);
                    auto sp2 = arena.allocate<double>(c2);
                    if (!sp2.empty()) {
                        sp2[0] = 1.0;
                        sp2[sp2.size() - 1] = 2.0;
                    }
                }
            } else if (action == 2) {
                // Intentionally test overflow / capacity exceeded handling
                const std::size_t huge = fdp.ConsumeBool()
                    ? (std::numeric_limits<std::size_t>::max() / sizeof(double) + 1)
                    : (cap_bytes / sizeof(double) + 64);
                auto sp = arena.allocate<double>(huge);
                (void)sp;
            } else if (action == 3) {
                arena.reset();
            } else {
                const std::size_t vec_n = fdp.ConsumeIntegralInRange<std::size_t>(0, 256);
                keisan::aligned_vector<double> vec(vec_n, 1.5);
                const std::size_t stride = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
                const std::size_t span_n = (vec_n == 0) ? 0 : ((vec_n - 1) / stride + 1);
                keisan::StridedSpan<double> ss(vec.empty() ? nullptr : vec.data(), span_n, stride);
                if (span_n > 0) {
                    const std::size_t off = fdp.ConsumeIntegralInRange<std::size_t>(0, span_n);
                    const std::size_t cnt = fdp.ConsumeIntegralInRange<std::size_t>(0, span_n - off);
                    auto sub = ss.subspan(off, cnt);
                    for (std::size_t i = 0; i < sub.size(); ++i) {
                        sub[i] += static_cast<double>(i);
                    }
                }
            }
        } catch (const std::exception&) {
            // Expected validation/capacity exceptions are non-fatal
        }
    }

    return 0;
}
