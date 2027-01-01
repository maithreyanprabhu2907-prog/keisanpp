#pragma once

/*
 * keisan/ksimd.hpp
 *
 * Public umbrella for portable SIMD traits, backends, and platform config.
 * Implementation is modularized under include/keisan/config/ and include/keisan/simd/.
 */

#include "config/platform.hpp"
#include "simd/traits.hpp"
#include "simd/backends/std_simd.hpp"
#include "simd/backends/avx512.hpp"
#include "simd/backends/avx.hpp"
#include "simd/backends/sse2.hpp"
#include "simd/backends/neon.hpp"
#include "simd/backends/sve.hpp"
#include "simd/backends/rvv.hpp"
#include "simd/backends/scalar.hpp"
#include "simd/ops.hpp"
#include "simd/integers.hpp"
#include "simd/half.hpp"
#include "simd/math/common.hpp"
#include "simd/math/trig_reduce.hpp"
#include "simd/math/exp_log.hpp"
#include "simd/math/trig.hpp"
#include "simd/math/hyp.hpp"
#include "simd/math/pow.hpp"
#include "simd/math/special.hpp"
