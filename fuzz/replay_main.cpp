#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size);

namespace {

int replay_file(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) {
        std::fprintf(stderr, "fuzz_replay: failed to open %s\n", p.string().c_str());
        return 1;
    }
    const std::streamsize sz = in.tellg();
    in.seekg(0, std::ios::beg);

    std::vector<uint8_t> buf(sz > 0 ? static_cast<std::size_t>(sz) : 0);
    if (sz > 0 && !in.read(reinterpret_cast<char*>(buf.data()), sz)) {
        std::fprintf(stderr, "fuzz_replay: failed to read %s\n", p.string().c_str());
        return 1;
    }
    const uint8_t dummy = 0;
    const uint8_t* ptr = buf.empty() ? &dummy : buf.data();
    return LLVMFuzzerTestOneInput(ptr, buf.size());
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <corpus_dir_or_file>...\n", argv[0]);
        return 1;
    }
    std::size_t count = 0;
    for (int i = 1; i < argc; ++i) {
        const std::filesystem::path p(argv[i]);
        if (!std::filesystem::exists(p)) {
            std::fprintf(stderr, "fuzz_replay: path does not exist: %s\n", argv[i]);
            return 1;
        }
        if (std::filesystem::is_directory(p)) {
            std::vector<std::filesystem::path> files;
            for (const auto& entry : std::filesystem::directory_iterator(p)) {
                if (entry.is_regular_file()) {
                    files.push_back(entry.path());
                }
            }
            std::sort(files.begin(), files.end());
            for (const auto& f : files) {
                replay_file(f);
                ++count;
            }
        } else if (std::filesystem::is_regular_file(p)) {
            replay_file(p);
            ++count;
        }
    }
    std::printf("fuzz_replay: replayed %zu corpus input(s) successfully\n", count);
    return 0;
}
