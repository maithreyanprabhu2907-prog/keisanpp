#pragma once

/*
 * keisan/matrix_free.hpp
 *
 * Public umbrella for mesh/element-aware cell-batching, deterministic
 * conflict-free graph coloring, and parallel face-integral matrix-free scheduling.
 */

#include "matrix_free/checks.hpp"
#include "matrix_free/coloring.hpp"
#include "matrix_free/cell_batch.hpp"
#include "matrix_free/scheduler.hpp"
#include "matrix_free/workstream_checks.hpp"
#include "matrix_free/workstream.hpp"
#include "matrix_free/dg_sumfact_checks.hpp"
#include "matrix_free/dg_sumfact.hpp"
