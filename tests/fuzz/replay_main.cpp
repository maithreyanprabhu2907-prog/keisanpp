#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size);

namespace {

int replay_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "fuzz_replay: failed to open %s\n", p.string().c_str());
        return 1;
    }
    std::vector<uint8_t> buf;
    char chunk[4096];
    while (f) {
        f.read(chunk, sizeof(chunk));
        const std::streamsize n = f.gcount();
        if (n > 0) {
            const auto* bytes = reinterpret_cast<const uint8_t*>(chunk);
            buf.insert(buf.end(), bytes, bytes + static_cast<std::size_t>(n));
        }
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
        const std::filesystem::path path = argv[i];
        std::error_code ec;
        const auto status = std::filesystem::status(path, ec);
        if (ec || !std::filesystem::exists(status)) {
            std::fprintf(stderr, "fuzz_replay: path does not exist: %s\n", argv[i]);
            return 1;
        }
        if (std::filesystem::is_directory(status)) {
            std::vector<std::filesystem::path> files;
            auto it = std::filesystem::directory_iterator(path, ec);
            if (ec) {
                std::fprintf(stderr, "fuzz_replay: failed to open dir: %s\n", argv[i]);
                return 1;
            }
            for (const auto end = std::filesystem::directory_iterator{}; !ec && it != end; it.increment(ec)) {
                std::error_code entry_ec;
                if (it->is_regular_file(entry_ec) && !entry_ec) {
                    files.push_back(it->path());
                }
            }
            if (ec) {
                std::fprintf(stderr, "fuzz_replay: failed to read dir: %s\n", argv[i]);
                return 1;
            }
            std::sort(files.begin(), files.end());
            for (const auto& f : files) {
                if (replay_file(f) != 0) return 1;
                ++count;
            }
        } else if (std::filesystem::is_regular_file(status)) {
            if (replay_file(path) != 0) return 1;
            ++count;
        }
    }
    std::printf("fuzz_replay: replayed %zu corpus input(s) successfully\n", count);
    return 0;
}
