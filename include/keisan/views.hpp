#pragma once

/*
 * keisan/views.hpp
 *
 * Public umbrella for MatrixView, TensorView3D, TensorViewND, DynTensorView,
 * optional C++23 std::mdspan interop, and view overloads for matvec / contract_axis.
 * Implementation is modularized under include/keisan/views/.
 */

#include "views/checks.hpp"
#include "views/tensor_view_nd.hpp"
#include "views/nd_expr.hpp"
#include "views/matrix_view.hpp"
#include "views/tensor_view3d.hpp"
#include "views/view_ops.hpp"
#include "views/self_adjoint_view.hpp"
#include "views/diagonal_view.hpp"
#include "views/triangular_view.hpp"
