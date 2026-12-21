#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <dirent.h>
#include <string>
#include <sys/stat.h>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size);

namespace {

int replay_file(const std::string& p) {
    std::FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "fuzz_replay: failed to open %s\n", p.c_str());
        return 1;
    }
    std::vector<uint8_t> buf;
    uint8_t chunk[4096];
    while (true) {
        const std::size_t n = std::fread(chunk, 1, sizeof(chunk), f);
        if (n > 0) {
            buf.insert(buf.end(), chunk, chunk + n);
        }
        if (n < sizeof(chunk)) {
            break;
        }
    }
    std::fclose(f);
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
        const std::string path = argv[i];
        struct stat st {};
        if (stat(path.c_str(), &st) != 0) {
            std::fprintf(stderr, "fuzz_replay: path does not exist: %s\n", argv[i]);
            return 1;
        }
        if (S_ISDIR(st.st_mode)) {
            DIR* dir = opendir(path.c_str());
            if (!dir) {
                std::fprintf(stderr, "fuzz_replay: failed to open dir: %s\n", argv[i]);
                return 1;
            }
            std::vector<std::string> files;
            while (struct dirent* ent = readdir(dir)) {
                const std::string name = ent->d_name;
                if (name == "." || name == "..") continue;
                const std::string full = path + "/" + name;
                struct stat fst {};
                if (stat(full.c_str(), &fst) == 0 && S_ISREG(fst.st_mode)) {
                    files.push_back(full);
                }
            }
            closedir(dir);
            std::sort(files.begin(), files.end());
            for (const auto& f : files) {
                if (replay_file(f) != 0) return 1;
                ++count;
            }
        } else if (S_ISREG(st.st_mode)) {
            if (replay_file(path) != 0) return 1;
            ++count;
        }
    }
    std::printf("fuzz_replay: replayed %zu corpus input(s) successfully\n", count);
    return 0;
}
