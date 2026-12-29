#include <keisan/keisan.hpp>
#include <iostream>

int main() {
    using namespace keisan::ops; // required: ADL does not find operators for STL containers/scalars

    keisan::aligned_vector<double> scale_vec(1024, 2.0), weight_vec(1024, 3.0), offset_vec(1024, 1.5), result(1024);

    // Lazy expression AST: zero temporary allocations, single fused pass
    keisan::assign(result, keisan::clamp(keisan::fma(scale_vec, weight_vec, -offset_vec), 0.0, 10.0));
    result += 0.5 * offset_vec;

    std::cout << "result[0]=" << result[0] << " norm_l2=" << keisan::norm_l2(result) << "\n";
    return 0;
}
