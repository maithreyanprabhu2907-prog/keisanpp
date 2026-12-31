// Alive2 LLVM-IR equivalence target for matrix_free batched gather/scatter lane loops
// vs independent scalar reference implementations under -fno-fast-math -ffp-contract=off.
//
// Each function returns the requested output element (universal over out_idx) from fixed
// stack buffers so Alive2 checks bit-exact IR equivalence with zero pointer-aliasing or sret:
//   (1) gather_cell_batch_unchecked (LaneWidth=4, full active=4)
//   (2) gather_cell_batch_unchecked (LaneWidth=4, partial tail active=2, zero-filled tail)
//   (3) scatter_add_cell_batch_unchecked (LaneWidth=4, partial tail active=3, tail ignored)
//   (4) gather_face_side_batch_unchecked (LaneWidth=4, active=2, orientation reversal)
//   (5) scatter_add_face_side_batch_unchecked (LaneWidth=4, active=2, orientation reversal)
//   (6) compute_batch_count_checked (LaneWidth=4 and LaneWidth=8, overflow-free ceil-div)
#include <cstddef>
#include <cstdint>
#include <span>

#include "keisan/matrix_free/cell_batch.hpp"
#include "keisan/matrix_free/checks.hpp"

namespace {

inline std::size_t ref_face_map(std::uint32_t local_face, std::size_t fd, std::uint32_t orient) noexcept {
    const std::size_t f = static_cast<std::size_t>(local_face);
    const std::size_t pos = (orient == 0u) ? fd : (1u - fd);
    return f * 2u + pos;
}

} // namespace

// 1. Batched cell gather (LaneWidth=4, full 4 active lanes, 2 DoFs/cell).
extern "C" double src_gather_cell_batch_w4_full(
    double g0, double g1, double g2, double g3,
    double g4, double g5, double g6, double g7,
    std::size_t out_idx
) noexcept {
    const double global_src[8] = {g0, g1, g2, g3, g4, g5, g6, g7};
    const std::size_t cell_dofs[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::size_t batch_ids[4] = {3, 0, 2, 1};
    double out[8]{};
    for (std::size_t ld = 0; ld < 2; ++ld) {
        for (std::size_t l = 0; l < 4; ++l) {
            out[ld * 4 + l] = global_src[cell_dofs[batch_ids[l] * 2 + ld]];
        }
    }
    return out[out_idx & 7u];
}

extern "C" double tgt_gather_cell_batch_w4_full(
    double g0, double g1, double g2, double g3,
    double g4, double g5, double g6, double g7,
    std::size_t out_idx
) noexcept {
    const double global_src[8] = {g0, g1, g2, g3, g4, g5, g6, g7};
    const std::size_t cell_dofs[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::size_t batch_ids[4] = {3, 0, 2, 1};
    double out[8]{};
    const keisan::matrix_free::MeshCellConnectivity mesh{
        4, 2, std::span<const std::size_t>(cell_dofs, 8)
    };
    const keisan::matrix_free::EntityBatchView<double, 4> dst{out, 2, 4};
    keisan::matrix_free::detail::gather_cell_batch_unchecked(
        mesh,
        std::span<const std::size_t>(batch_ids, 4),
        std::span<const double>(global_src, 8),
        dst
    );
    return out[out_idx & 7u];
}

// 2. Batched cell gather (LaneWidth=4, partial tail active=2, zero-filled inactive lanes).
extern "C" double src_gather_cell_batch_w4_tail2(
    double g0, double g1, double g2, double g3,
    std::size_t out_idx
) noexcept {
    const double global_src[4] = {g0, g1, g2, g3};
    const std::size_t cell_dofs[4] = {2, 0, 1, 3};
    const std::size_t batch_ids[2] = {1, 0};
    double out[8]{};
    for (std::size_t ld = 0; ld < 2; ++ld) {
        for (std::size_t l = 0; l < 2; ++l) {
            out[ld * 4 + l] = global_src[cell_dofs[batch_ids[l] * 2 + ld]];
        }
        out[ld * 4 + 2] = 0.0;
        out[ld * 4 + 3] = 0.0;
    }
    return out[out_idx & 7u];
}

extern "C" double tgt_gather_cell_batch_w4_tail2(
    double g0, double g1, double g2, double g3,
    std::size_t out_idx
) noexcept {
    const double global_src[4] = {g0, g1, g2, g3};
    const std::size_t cell_dofs[4] = {2, 0, 1, 3};
    const std::size_t batch_ids[2] = {1, 0};
    double out[8]{};
    const keisan::matrix_free::MeshCellConnectivity mesh{
        2, 2, std::span<const std::size_t>(cell_dofs, 4)
    };
    const keisan::matrix_free::EntityBatchView<double, 4> dst{out, 2, 2};
    keisan::matrix_free::detail::gather_cell_batch_unchecked(
        mesh,
        std::span<const std::size_t>(batch_ids, 2),
        std::span<const double>(global_src, 4),
        dst
    );
    return out[out_idx & 7u];
}

// 3. Batched cell scatter-add (LaneWidth=4, partial tail active=3, tail lane ignored).
extern "C" double src_scatter_add_cell_batch_w4_tail3(
    double b0, double b1, double b2, double b3,
    double d0, double d1, double d2,
    std::size_t out_idx
) noexcept {
    const double in[4] = {b0, b1, b2, b3};
    double out[3] = {d0, d1, d2};
    const std::size_t cell_dofs[3] = {0, 1, 2};
    const std::size_t batch_ids[3] = {2, 0, 1};
    for (std::size_t ld = 0; ld < 1; ++ld) {
        for (std::size_t l = 0; l < 3; ++l) {
            out[cell_dofs[batch_ids[l] * 1 + ld]] += in[ld * 4 + l];
        }
    }
    return out[(out_idx < 3u) ? out_idx : 0u];
}

extern "C" double tgt_scatter_add_cell_batch_w4_tail3(
    double b0, double b1, double b2, double b3,
    double d0, double d1, double d2,
    std::size_t out_idx
) noexcept {
    const double in[4] = {b0, b1, b2, b3};
    double out[3] = {d0, d1, d2};
    const std::size_t cell_dofs[3] = {0, 1, 2};
    const std::size_t batch_ids[3] = {2, 0, 1};
    const keisan::matrix_free::MeshCellConnectivity mesh{
        3, 1, std::span<const std::size_t>(cell_dofs, 3)
    };
    const keisan::matrix_free::EntityBatchView<const double, 4> src{in, 1, 3};
    keisan::matrix_free::detail::scatter_add_cell_batch_unchecked(
        mesh,
        std::span<const std::size_t>(batch_ids, 3),
        src,
        std::span<double>(out, 3)
    );
    return out[(out_idx < 3u) ? out_idx : 0u];
}

// 4. Batched face-side gather (LaneWidth=4, active=2, 2 DoFs/face, orientation reversal).
extern "C" double src_gather_face_batch_w4_tail2(
    double g0, double g1, double g2, double g3,
    double g4, double g5, double g6, double g7,
    std::size_t out_idx
) noexcept {
    const double global_src[8] = {g0, g1, g2, g3, g4, g5, g6, g7};
    const std::size_t cell_dofs[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::size_t cell_ids[2] = {0, 1};
    const std::uint32_t local_faces[2] = {0u, 1u};
    const std::uint32_t orientations[2] = {0u, 1u};
    double out[8]{};
    for (std::size_t fd = 0; fd < 2; ++fd) {
        for (std::size_t l = 0; l < 2; ++l) {
            const std::size_t ld = ref_face_map(local_faces[l], fd, orientations[l]);
            out[fd * 4 + l] = global_src[cell_dofs[cell_ids[l] * 4 + ld]];
        }
        out[fd * 4 + 2] = 0.0;
        out[fd * 4 + 3] = 0.0;
    }
    return out[out_idx & 7u];
}

extern "C" double tgt_gather_face_batch_w4_tail2(
    double g0, double g1, double g2, double g3,
    double g4, double g5, double g6, double g7,
    std::size_t out_idx
) noexcept {
    const double global_src[8] = {g0, g1, g2, g3, g4, g5, g6, g7};
    const std::size_t cell_dofs[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::size_t cell_ids[2] = {0, 1};
    const std::uint32_t local_faces[2] = {0u, 1u};
    const std::uint32_t orientations[2] = {0u, 1u};
    double out[8]{};
    const keisan::matrix_free::MeshCellConnectivity mesh{
        2, 4, std::span<const std::size_t>(cell_dofs, 8)
    };
    const keisan::matrix_free::EntityBatchView<double, 4> dst{out, 2, 2};
    keisan::matrix_free::detail::gather_face_side_batch_unchecked(
        mesh,
        std::span<const std::size_t>(cell_ids, 2),
        std::span<const std::uint32_t>(local_faces, 2),
        std::span<const std::uint32_t>(orientations, 2),
        2, ref_face_map,
        std::span<const double>(global_src, 8),
        dst
    );
    return out[out_idx & 7u];
}

// 5. Batched face-side scatter-add (LaneWidth=4, active=2, 2 DoFs/face, tail ignored, float IEEE-754).
extern "C" float src_scatter_add_face_batch_w4_tail2(
    float b0, float b1, float b4, float b5,
    float d0, float d1, float d2, float d3,
    std::size_t out_idx
) noexcept {
    const float in[8] = {b0, b1, 0.0f, 0.0f, b4, b5, 0.0f, 0.0f};
    float out[4] = {d0, d1, d2, d3};
    const std::size_t cell_dofs[8] = {0, 1, 2, 3, 0, 1, 2, 3};
    const std::size_t cell_ids[2] = {0, 1};
    const std::uint32_t local_faces[2] = {0u, 1u};
    const std::uint32_t orientations[2] = {0u, 1u};
    for (std::size_t fd = 0; fd < 2; ++fd) {
        for (std::size_t l = 0; l < 2; ++l) {
            const std::size_t ld = ref_face_map(local_faces[l], fd, orientations[l]);
            out[cell_dofs[cell_ids[l] * 4 + ld]] += in[fd * 4 + l];
        }
    }
    return out[out_idx & 3u];
}

extern "C" float tgt_scatter_add_face_batch_w4_tail2(
    float b0, float b1, float b4, float b5,
    float d0, float d1, float d2, float d3,
    std::size_t out_idx
) noexcept {
    const float in[8] = {b0, b1, 0.0f, 0.0f, b4, b5, 0.0f, 0.0f};
    float out[4] = {d0, d1, d2, d3};
    const std::size_t cell_dofs[8] = {0, 1, 2, 3, 0, 1, 2, 3};
    const std::size_t cell_ids[2] = {0, 1};
    const std::uint32_t local_faces[2] = {0u, 1u};
    const std::uint32_t orientations[2] = {0u, 1u};
    const keisan::matrix_free::MeshCellConnectivity mesh{
        2, 4, std::span<const std::size_t>(cell_dofs, 8)
    };
    const keisan::matrix_free::EntityBatchView<const float, 4> src{in, 2, 2};
    keisan::matrix_free::detail::scatter_add_face_side_batch_unchecked(
        mesh,
        std::span<const std::size_t>(cell_ids, 2),
        std::span<const std::uint32_t>(local_faces, 2),
        std::span<const std::uint32_t>(orientations, 2),
        2, ref_face_map,
        src,
        std::span<float>(out, 4)
    );
    return out[out_idx & 3u];
}

// 6. Overflow-safe batch count equivalence for LaneWidth=4 and LaneWidth=8.
extern "C" std::size_t src_batch_count_w4(std::size_t n) noexcept {
    return (n == 0) ? 0 : (1 + (n - 1) / 4);
}
extern "C" std::size_t tgt_batch_count_w4(std::size_t n) noexcept {
    std::size_t out = 0;
    (void)keisan::matrix_free::detail::compute_batch_count_checked(n, 4, out);
    return out;
}

extern "C" std::size_t src_batch_count_w8(std::size_t n) noexcept {
    return (n == 0) ? 0 : (1 + (n - 1) / 8);
}
extern "C" std::size_t tgt_batch_count_w8(std::size_t n) noexcept {
    std::size_t out = 0;
    (void)keisan::matrix_free::detail::compute_batch_count_checked(n, 8, out);
    return out;
}
