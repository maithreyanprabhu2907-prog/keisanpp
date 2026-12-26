#pragma once

// keisan/sparse/validation.hpp - CSR validation helpers and common sparse utilities.

#include "../kcore.hpp"
#include "../kmem.hpp"
#include "../kreduce.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
#include <omp.h>
#endif

namespace keisan {

    namespace detail {

        enum class CsrStatus : unsigned char {
            ok = 0,
            overflow,
            null_row_ptr,
            non_zero_base,
            non_monotonic_row_ptr,
            null_col_idx,
            col_out_of_range
        };

        struct SizeCheckResult {
            CsrStatus status;
            std::size_t value;
        };

        struct CsrValidateResult {
            CsrStatus status;
            std::size_t nnz;
        };

        [[nodiscard]] KEISAN_HOST_DEVICE constexpr SizeCheckResult checked_add_size_leaf(
            std::size_t a,
            std::size_t b
        ) noexcept {
            if (a > std::numeric_limits<std::size_t>::max() - b) {
                return {CsrStatus::overflow, 0};
            }
            return {CsrStatus::ok, a + b};
        }

        [[nodiscard]] KEISAN_HOST_DEVICE constexpr SizeCheckResult checked_mul_size_leaf(
            std::size_t a,
            std::size_t b
        ) noexcept {
            if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
                return {CsrStatus::overflow, 0};
            }
            return {CsrStatus::ok, a * b};
        }

        template<typename T>
        [[nodiscard]] constexpr bool exceeds_drop_tol(const T& val, real_of_t<T> drop_tol) noexcept {
            if (drop_tol == real_of_t<T>{0}) {
                return val != T{0};
            }
            if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
                if (drop_tol < real_of_t<T>{0}) {
                    return true;
                }
                using U = std::make_unsigned_t<T>;
                const U mag = (val < T{0})
                    ? static_cast<U>(U{0} - static_cast<U>(val))
                    : static_cast<U>(val);
                return mag > static_cast<U>(drop_tol);
            } else if constexpr (std::is_integral_v<T>) {
                return val > drop_tol;
            } else {
                return std::abs(val) > drop_tol;
            }
        }

        template<typename IndexT>
        [[nodiscard]] KEISAN_HOST_DEVICE constexpr CsrValidateResult validate_csr_row_ptr_leaf(
            std::size_t rows,
            const IndexT* row_ptr
        ) noexcept {
            if (rows == 0) {
                return {CsrStatus::ok, 0};
            }
            if (row_ptr == nullptr) {
                return {CsrStatus::null_row_ptr, 0};
            }
            if (row_ptr[0] != IndexT{0}) {
                return {CsrStatus::non_zero_base, 0};
            }
            for (std::size_t r = 0; r < rows; ++r) {
                if (row_ptr[r + 1] < row_ptr[r]) {
                    return {CsrStatus::non_monotonic_row_ptr, 0};
                }
            }
            return {CsrStatus::ok, static_cast<std::size_t>(row_ptr[rows])};
        }

        template<typename IndexT>
        [[nodiscard]] KEISAN_HOST_DEVICE constexpr CsrStatus validate_csr_col_idx_leaf(
            std::size_t nnz,
            std::size_t cols,
            const IndexT* col_idx
        ) noexcept {
            if (nnz == 0) {
                return CsrStatus::ok;
            }
            if (col_idx == nullptr) {
                return CsrStatus::null_col_idx;
            }
            for (std::size_t k = 0; k < nnz; ++k) {
                if (col_idx[k] < IndexT{0} || static_cast<std::size_t>(col_idx[k]) >= cols) {
                    return CsrStatus::col_out_of_range;
                }
            }
            return CsrStatus::ok;
        }

        template<typename IndexT>
        [[nodiscard]] KEISAN_HOST_DEVICE constexpr CsrValidateResult validate_csr_structure_leaf(
            std::size_t rows,
            std::size_t cols,
            const IndexT* row_ptr,
            const IndexT* col_idx
        ) noexcept {
            const CsrValidateResult rp = validate_csr_row_ptr_leaf(rows, row_ptr);
            if (rp.status != CsrStatus::ok) {
                return rp;
            }
            const CsrStatus ci = validate_csr_col_idx_leaf(rp.nnz, cols, col_idx);
            if (ci != CsrStatus::ok) {
                return {ci, 0};
            }
            return rp;
        }

        [[nodiscard]] constexpr std::size_t checked_add_size(std::size_t a, std::size_t b, const char* msg) {
            const SizeCheckResult res = checked_add_size_leaf(a, b);
            if (res.status != CsrStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, msg);
            }
            return res.value;
        }

        [[nodiscard]] constexpr std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* msg) {
            const SizeCheckResult res = checked_mul_size_leaf(a, b);
            if (res.status != CsrStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, msg);
            }
            return res.value;
        }

        template<typename IndexT>
        KEISAN_HOST_DEVICE constexpr std::size_t validate_csr_row_ptr(std::size_t rows, const IndexT* row_ptr) {
            const CsrValidateResult res = validate_csr_row_ptr_leaf(rows, row_ptr);
            if (res.status == CsrStatus::null_row_ptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CSR null row_ptr for non-empty matrix");
            } else if (res.status == CsrStatus::non_zero_base) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CSR row_ptr[0] must be 0");
            } else if (res.status == CsrStatus::non_monotonic_row_ptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CSR row_ptr must be non-decreasing");
            }
            return res.nnz;
        }

        template<typename IndexT>
        KEISAN_HOST_DEVICE constexpr void validate_csr_col_idx(std::size_t nnz, std::size_t cols, const IndexT* col_idx) {
            const CsrStatus st = validate_csr_col_idx_leaf(nnz, cols, col_idx);
            if (st == CsrStatus::null_col_idx) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CSR null col_idx for nnz > 0");
            } else if (st == CsrStatus::col_out_of_range) {
                KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: CSR col_idx out of range");
            }
        }

        template<typename IndexT>
        KEISAN_HOST_DEVICE constexpr void validate_csr_structure(
            std::size_t rows,
            std::size_t cols,
            const IndexT* row_ptr,
            const IndexT* col_idx
        ) {
            const std::size_t nnz = validate_csr_row_ptr(rows, row_ptr);
            validate_csr_col_idx(nnz, cols, col_idx);
        }

    } // namespace detail

} // namespace keisan
