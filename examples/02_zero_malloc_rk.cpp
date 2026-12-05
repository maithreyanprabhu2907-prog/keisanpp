#include <keisan/keisan.hpp>
#include <iostream>
#include <span>

int main() {
    using namespace keisan::ops;

    constexpr std::size_t num_dofs = 512;
    keisan::aligned_vector<double> state(num_dofs, 1.0), rhs_eval(num_dofs, 0.25);

    // Pre-allocate once before the time loop
    keisan::WorkspaceArena arena(64 * 1024);

    for (int step = 0; step < 3; ++step) {
        arena.reset();
        std::span<double> rk_stage1 = arena.allocate<double>(num_dofs);
        std::span<double> stage_state = arena.allocate<double>(num_dofs);

        keisan::assign_into(rk_stage1.data(), num_dofs, rhs_eval * 2.0);
        keisan::assign_into(stage_state.data(), num_dofs, state + 0.5 * rk_stage1);
        state += 0.1 * stage_state;
    }

    std::cout << "after 3 RK steps state[0]=" << state[0] << "\n";
    return 0;
}
