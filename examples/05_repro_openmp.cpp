#include <keisan/keisan.hpp>
#include <iostream>
#include <vector>

int main() {
    std::vector<double> vec_a(4096, 0.1), vec_b(4096, 0.2);

    double fast_dot  = keisan::dot(vec_a, vec_b, keisan::ReductionPolicy::FAST);
    double repro_dot = keisan::dot_reproducible(vec_a, vec_b);
    double par_dot   = keisan::dot_parallel(vec_a, vec_b);

    std::cout << "fast=" << fast_dot << " repro=" << repro_dot << " par=" << par_dot << "\n";
    return 0;
}
