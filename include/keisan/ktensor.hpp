#pragma once

/*
 * keisan/ktensor.hpp
 *
 * Public umbrella for matvec, gather/scatter_add, batched SoA solvers,
 * AoS<->SoA transpositions, and 3D / arbitrary-rank tensor contractions.
 * Implementation is modularized under include/keisan/tensor/.
 */

#include "tensor/matvec.hpp"
#include "tensor/gather_scatter.hpp"
#include "tensor/batched_soa.hpp"
#include "tensor/transpose.hpp"
#include "tensor/contract_3d.hpp"
#include "tensor/contract_nd.hpp"
