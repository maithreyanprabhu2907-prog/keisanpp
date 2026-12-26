#pragma once

/*
 * keisan/kcore.hpp
 *
 * Public umbrella for expression AST, aliasing safety, fused assign, operators, and math.
 * Implementation is modularized under include/keisan/simd/complex.hpp and include/keisan/core/.
 */

#include "simd/complex.hpp"
#include "core/ops.hpp"
#include "core/ast.hpp"
#include "core/aliasing.hpp"
#include "core/assign.hpp"
#include "core/operators.hpp"
#include "core/math.hpp"
