#pragma once

/*
 * keisan/sparse.hpp
 *
 * Public umbrella for CSR matrices, SpMV, preconditioners, and Krylov solvers.
 * Implementation is modularized under include/keisan/sparse/.
 */

#include "sparse/validation.hpp"
#include "sparse/csr.hpp"
#include "sparse/spmv.hpp"
#include "sparse/preconditioners.hpp"
#include "sparse/krylov/cg_gmres.hpp"
#include "sparse/krylov/bicgstab.hpp"
