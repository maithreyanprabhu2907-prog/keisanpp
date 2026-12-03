#include <keisan/keisan.hpp>
#include <iostream>
#include <span>
#include <vector>

int main() {
    constexpr std::size_t system_size = 3;
    constexpr std::size_t num_elements = 16;

    std::vector<double> matrices_soa(system_size * system_size * num_elements, 0.0);
    std::vector<double> rhs_soa(system_size * num_elements, 0.0);
    std::vector<double> solutions_soa(system_size * num_elements, 0.0);

    for (std::size_t elem_idx = 0; elem_idx < num_elements; ++elem_idx) {
        for (std::size_t row = 0; row < system_size; ++row) {
            matrices_soa[(row * system_size + row) * num_elements + elem_idx] = 4.0 + static_cast<double>(row);
            rhs_soa[row * num_elements + elem_idx] = (4.0 + static_cast<double>(row)) * static_cast<double>(row + 1);
        }
    }

    keisan::solve_batched_soa<system_size>(
        keisan::SoaBatchView<const double, system_size * system_size>(std::span<const double>(matrices_soa), num_elements),
        keisan::SoaBatchView<const double, system_size>(std::span<const double>(rhs_soa), num_elements),
        keisan::SoaBatchView<double, system_size>(std::span<double>(solutions_soa), num_elements)
    );
    std::cout << "solutions_soa[0][0]=" << solutions_soa[0] << " solutions_soa[2][0]=" << solutions_soa[2 * num_elements] << "\n";
    return 0;
}
