#include <keisan/keisan.hpp>

#include <cmath>

int main() {
    using namespace keisan::ops;

    keisan::aligned_vector<double> a(64, 1.0), b(64, 2.0), out(64, 0.0);
    keisan::assign(out, a + 0.5 * b);
    if (std::abs(out[0] - 2.0) > 1e-12 || std::abs(keisan::sum(out) - 128.0) > 1e-10) {
        return 1;
    }
    return 0;
}
