#include <keisan/keisan.hpp>
#include <iostream>
#include <vector>

int main() {
    constexpr std::size_t num_nodes_1d = 4;
    std::vector<double> diff_matrix(num_nodes_1d * num_nodes_1d, 0.0);
    std::vector<double> input_field(num_nodes_1d * num_nodes_1d * num_nodes_1d, 1.0);
    std::vector<double> scratch_field(num_nodes_1d * num_nodes_1d * num_nodes_1d);
    std::vector<double> output_field(num_nodes_1d * num_nodes_1d * num_nodes_1d);
    for (std::size_t row = 0; row < num_nodes_1d; ++row) diff_matrix[row * num_nodes_1d + row] = 2.0;

    // 3D tensor-product sum-factorization along X, Y, Z
    keisan::contract_axis<keisan::Axis::X, num_nodes_1d>(diff_matrix.data(), input_field.data(), output_field.data(), num_nodes_1d, num_nodes_1d, num_nodes_1d);
    keisan::contract_axis<keisan::Axis::Y, num_nodes_1d>(diff_matrix.data(), output_field.data(), scratch_field.data(), num_nodes_1d, num_nodes_1d, num_nodes_1d);
    keisan::contract_axis<keisan::Axis::Z, num_nodes_1d>(diff_matrix.data(), scratch_field.data(), output_field.data(), num_nodes_1d, num_nodes_1d, num_nodes_1d);

    std::cout << "contracted output_field[0]=" << output_field[0] << "\n";
    return 0;
}
