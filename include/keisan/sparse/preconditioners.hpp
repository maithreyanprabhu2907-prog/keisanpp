#pragma once

// keisan/sparse/preconditioners.hpp - Jacobi, BlockJacobi, and ILU(0) preconditioners

#include "spmv.hpp"

namespace keisan {

    // ============================================================================
    // Preconditioners
    // ============================================================================

    enum class PreconditionerStatus : unsigned char {
        ok = 0,
        singular,
        non_finite,
        uninitialized
    };

    template<typename T, typename IndexT = std::size_t>
    class JacobiPreconditioner {
    public:
        using value_type = T;
        using index_type = IndexT;
        using size_type = std::size_t;

        JacobiPreconditioner() noexcept = default;

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        explicit JacobiPreconditioner(CsrMatrixView<MatT, IndexT> A) {
            setup(A);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        explicit JacobiPreconditioner(const CsrMatrix<MatT, IndexT>& A) {
            setup(A.view());
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(CsrMatrixView<MatT, IndexT> A) {
            initialized_ = false;
            singular_diagonals_ = 0;
            non_finite_diagonals_ = 0;
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: JacobiPreconditioner requires a square matrix");
            const std::size_t n = A.rows();
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_csr_structure(n, A.cols(), A.row_ptr(), A.col_idx());
#endif
            inv_diag_.assign(n, T{1});
            if (n == 0) {
                initialized_ = true;
                return;
            }

            const IndexT* KEISAN_RESTRICT row_ptr = A.row_ptr();
            const IndexT* KEISAN_RESTRICT col_idx = A.col_idx();
            const MatT* KEISAN_RESTRICT vals = A.values();
            T* KEISAN_RESTRICT inv_d = inv_diag_.data();
            auto finite_val = [](const T& val) noexcept {
                if constexpr (detail::is_complex_v<T>) {
                    return std::isfinite(std::real(val)) && std::isfinite(std::imag(val));
                } else {
                    return std::isfinite(val);
                }
            };

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t singular_count = 0;
            std::size_t non_finite_count = 0;
            #pragma omp parallel for schedule(static) reduction(+:singular_count, non_finite_count) if(n >= 4096)
            for (std::ptrdiff_t r_signed = 0; r_signed < static_cast<std::ptrdiff_t>(n); ++r_signed) {
                const std::size_t r = static_cast<std::size_t>(r_signed);
                const std::size_t row_start = static_cast<std::size_t>(row_ptr[r]);
                const std::size_t row_end = static_cast<std::size_t>(row_ptr[r + 1]);
                T diag_val{0};
                for (std::size_t k = row_start; k < row_end; ++k) {
                    if (static_cast<std::size_t>(col_idx[k]) == r) {
                        diag_val += static_cast<T>(vals[k]);
                    }
                }
                if (!finite_val(diag_val)) {
                    ++non_finite_count;
                    inv_d[r] = T{1};
                } else if (diag_val == T{0}) {
                    ++singular_count;
                    inv_d[r] = T{1};
                } else {
                    const T inv = T{1} / diag_val;
                    if (!finite_val(inv)) {
                        ++non_finite_count;
                        inv_d[r] = T{1};
                    } else {
                        inv_d[r] = inv;
                    }
                }
            }
            singular_diagonals_ = singular_count;
            non_finite_diagonals_ = non_finite_count;
#else
            for (std::size_t r = 0; r < n; ++r) {
                const std::size_t row_start = static_cast<std::size_t>(row_ptr[r]);
                const std::size_t row_end = static_cast<std::size_t>(row_ptr[r + 1]);
                T diag_val{0};
                for (std::size_t k = row_start; k < row_end; ++k) {
                    if (static_cast<std::size_t>(col_idx[k]) == r) {
                        diag_val += static_cast<T>(vals[k]);
                    }
                }
                if (!finite_val(diag_val)) {
                    ++non_finite_diagonals_;
                    inv_d[r] = T{1};
                } else if (diag_val == T{0}) {
                    ++singular_diagonals_;
                    inv_d[r] = T{1};
                } else {
                    const T inv = T{1} / diag_val;
                    if (!finite_val(inv)) {
                        ++non_finite_diagonals_;
                        inv_d[r] = T{1};
                    } else {
                        inv_d[r] = inv;
                    }
                }
            }
#endif
            initialized_ = true;
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(const CsrMatrix<MatT, IndexT>& A) {
            setup(A.view());
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void apply(std::span<VecInT> in, std::span<VecOutT> out) const {
            if (!initialized_) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: JacobiPreconditioner::apply called before setup");
            }
            const std::size_t n = inv_diag_.size();
            KEISAN_CHECK_SIZE_EQ(in.size(), n, "keisan: JacobiPreconditioner::apply input size mismatch");
            KEISAN_CHECK_SIZE_EQ(out.size(), n, "keisan: JacobiPreconditioner::apply output size mismatch");
            if (n == 0) return;

            const bool exact_inplace =
                (static_cast<const void*>(in.data()) == static_cast<const void*>(out.data()))
                && std::is_same_v<std::remove_cv_t<VecInT>, std::remove_cv_t<VecOutT>>;
#if !defined(KEISAN_NO_CHECKS)
            if (!exact_inplace && detail::memory_ranges_overlap(in.data(), n * sizeof(VecInT), out.data(), n * sizeof(VecOutT))) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: JacobiPreconditioner::apply input and output must not partially overlap");
            }
#endif

            if (exact_inplace) {
                apply_impl<false, VecInT, VecOutT>(n, inv_diag_.data(), in.data(), out.data());
            } else {
                apply_impl<true, VecInT, VecOutT>(n, inv_diag_.data(), in.data(), out.data());
            }
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void operator()(std::span<VecInT> in, std::span<VecOutT> out) const {
            apply(in, out);
        }

        [[nodiscard]] std::size_t size() const noexcept { return inv_diag_.size(); }
        [[nodiscard]] const aligned_vector<T>& inv_diagonal() const noexcept { return inv_diag_; }
        [[nodiscard]] std::span<const T> inv_diagonal_span() const noexcept {
            return std::span<const T>(inv_diag_.data(), inv_diag_.size());
        }
        [[nodiscard]] std::size_t singular_diagonals() const noexcept { return singular_diagonals_; }
        [[nodiscard]] std::size_t non_finite_diagonals() const noexcept { return non_finite_diagonals_; }
        [[nodiscard]] bool has_singular_diagonals() const noexcept { return singular_diagonals_ > 0; }
        [[nodiscard]] bool has_non_finite_diagonals() const noexcept { return non_finite_diagonals_ > 0; }
        [[nodiscard]] PreconditionerStatus status() const noexcept {
            if (!initialized_) return PreconditionerStatus::uninitialized;
            if (non_finite_diagonals_ > 0) return PreconditionerStatus::non_finite;
            if (singular_diagonals_ > 0) return PreconditionerStatus::singular;
            return PreconditionerStatus::ok;
        }

    private:
        template<bool Restrict, typename VecInT, typename VecOutT>
        static void apply_impl(
            std::size_t n,
            const T* KEISAN_RESTRICT d,
            std::conditional_t<Restrict, const VecInT* KEISAN_RESTRICT, const VecInT*> x,
            std::conditional_t<Restrict, VecOutT* KEISAN_RESTRICT, VecOutT*> y
        ) noexcept {
            if constexpr (Restrict) {
                KEISAN_ASSERT_NO_ALIAS(y, n * sizeof(VecOutT), x, n * sizeof(VecInT));
            }
            KEISAN_ASSERT_NO_ALIAS(y, n * sizeof(VecOutT), d, n * sizeof(T));
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel for schedule(static) if(n >= 131072)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
                y[i] = static_cast<VecOutT>(d[i]) * static_cast<VecOutT>(x[i]);
            }
#else
            if constexpr (Restrict) {
                KEISAN_PRAGMA_SIMD
                for (std::size_t i = 0; i < n; ++i) {
                    y[i] = static_cast<VecOutT>(d[i]) * static_cast<VecOutT>(x[i]);
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    y[i] = static_cast<VecOutT>(d[i]) * static_cast<VecOutT>(x[i]);
                }
            }
#endif
        }
        aligned_vector<T> inv_diag_;
        std::size_t singular_diagonals_ = 0;
        std::size_t non_finite_diagonals_ = 0;
        bool initialized_ = false;
    };

    template<typename T, typename IndexT = std::size_t>
    class BlockJacobiPreconditioner {
    public:
        using value_type = T;
        using index_type = IndexT;
        using size_type = std::size_t;

        BlockJacobiPreconditioner() noexcept = default;

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        BlockJacobiPreconditioner(CsrMatrixView<MatT, IndexT> A, std::size_t block_size) {
            setup(A, block_size);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        BlockJacobiPreconditioner(const CsrMatrix<MatT, IndexT>& A, std::size_t block_size) {
            setup(A.view(), block_size);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(CsrMatrixView<MatT, IndexT> A, std::size_t block_size) {
            initialized_ = false;
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: BlockJacobiPreconditioner requires a square matrix");
            if (block_size == 0) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: BlockJacobiPreconditioner block_size must be >= 1");
            }
            const std::size_t n = A.rows();
            if (n % block_size != 0) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: BlockJacobiPreconditioner matrix size must be divisible by block_size");
            }

            singular_blocks_ = 0;
            non_finite_blocks_ = 0;
            const std::size_t num_blocks = n / block_size;
            if (n == 0) {
                n_ = 0;
                block_size_ = block_size;
                num_blocks_ = 0;
                inv_blocks_.clear();
                initialized_ = true;
                return;
            }
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_csr_structure(n, A.cols(), A.row_ptr(), A.col_idx());
#endif
            const std::size_t bs_sq = detail::checked_mul_size(block_size, block_size, "keisan: BlockJacobiPreconditioner block_size overflow");
            const std::size_t total_inv = detail::checked_mul_size(num_blocks, bs_sq, "keisan: BlockJacobiPreconditioner storage size overflow");

            const IndexT* KEISAN_RESTRICT row_ptr = A.row_ptr();
            const IndexT* KEISAN_RESTRICT col_idx = A.col_idx();
            const MatT* KEISAN_RESTRICT vals = A.values();

            constexpr std::size_t kStackWorkElems = 256;
            T stack_work[kStackWorkElems] = {};
            T* work = stack_work;
#if defined(KEISAN_STRICT_ZERO_MALLOC)
            if (bs_sq > kStackWorkElems) {
                KEISAN_THROW_BAD_ALLOC("keisan: BlockJacobiPreconditioner block too large for stack work buffer");
            }
#else
            aligned_vector<T> heap_work;
            if (bs_sq > kStackWorkElems) {
                heap_work.assign(bs_sq, T{0});
                work = heap_work.data();
            }
#endif
            // Commit persistent storage and dimensions only after validation and work setup succeed.
            inv_blocks_.assign(total_inv, T{0});
            n_ = n;
            block_size_ = block_size;
            num_blocks_ = num_blocks;
            const std::size_t bs = block_size;
            using RealT = real_of_t<T>;
            auto is_finite_entry = [](const T& val) noexcept {
                return std::isfinite(std::abs(val));
            };

            auto set_identity = [&](T* blk) noexcept {
                std::fill_n(blk, bs * bs, T{0});
                for (std::size_t i = 0; i < bs; ++i) {
                    blk[i * bs + i] = T{1};
                }
            };

            for (std::size_t b = 0; b < num_blocks_; ++b) {
                const std::size_t row_base = b * bs;
                T* inv_blk = inv_blocks_.data() + b * bs * bs;
                std::fill_n(work, bs * bs, T{0});
                set_identity(inv_blk);

                for (std::size_t r = 0; r < bs; ++r) {
                    const std::size_t global_r = row_base + r;
                    const std::size_t r_start = static_cast<std::size_t>(row_ptr[global_r]);
                    const std::size_t r_end = static_cast<std::size_t>(row_ptr[global_r + 1]);
                    for (std::size_t k = r_start; k < r_end; ++k) {
                        const std::size_t global_c = static_cast<std::size_t>(col_idx[k]);
                        if (global_c >= row_base && global_c < row_base + bs) {
                            work[r * bs + (global_c - row_base)] += static_cast<T>(vals[k]);
                        }
                    }
                }

                // Gauss-Jordan inversion with partial pivoting
                bool singular = false;
                bool non_finite = false;
                for (std::size_t i = 0; i < bs * bs; ++i) {
                    if (!is_finite_entry(work[i])) {
                        singular = true;
                        non_finite = true;
                        break;
                    }
                }
                for (std::size_t col = 0; !singular && col < bs; ++col) {
                    std::size_t piv = col;
                    RealT best = std::abs(work[col * bs + col]);
                    for (std::size_t r = col + 1; r < bs; ++r) {
                        const RealT cand = std::abs(work[r * bs + col]);
                        if (cand > best) {
                            best = cand;
                            piv = r;
                        }
                    }
                    if (!(best > RealT{0}) || !std::isfinite(best)) {
                        if (!std::isfinite(best)) {
                            non_finite = true;
                        }
                        singular = true;
                        break;
                    }
                    if (piv != col) {
                        for (std::size_t c = 0; c < bs; ++c) {
                            std::swap(work[col * bs + c], work[piv * bs + c]);
                            std::swap(inv_blk[col * bs + c], inv_blk[piv * bs + c]);
                        }
                    }
                    const T inv_piv = T{1} / work[col * bs + col];
                    if (!is_finite_entry(inv_piv)) {
                        non_finite = true;
                        singular = true;
                        break;
                    }
                    for (std::size_t c = 0; c < bs; ++c) {
                        work[col * bs + c] *= inv_piv;
                        inv_blk[col * bs + c] *= inv_piv;
                    }
                    for (std::size_t r = 0; r < bs; ++r) {
                        if (r == col) continue;
                        const T factor = work[r * bs + col];
                        if (factor == T{0}) continue;
                        for (std::size_t c = 0; c < bs; ++c) {
                            work[r * bs + c] -= factor * work[col * bs + c];
                            inv_blk[r * bs + c] -= factor * inv_blk[col * bs + c];
                        }
                    }
                }
                if (!singular) {
                    for (std::size_t i = 0; i < bs * bs; ++i) {
                        if (!is_finite_entry(work[i]) || !is_finite_entry(inv_blk[i])) {
                            singular = true;
                            non_finite = true;
                            break;
                        }
                    }
                }
                if (singular) {
                    set_identity(inv_blk);
                    ++singular_blocks_;
                    if (non_finite) {
                        ++non_finite_blocks_;
                    }
                }
            }
            initialized_ = true;
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(const CsrMatrix<MatT, IndexT>& A, std::size_t block_size) {
            setup(A.view(), block_size);
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void apply(std::span<VecInT> in, std::span<VecOutT> out) const {
            if (!initialized_) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: BlockJacobiPreconditioner::apply called before setup");
            }
            KEISAN_CHECK_SIZE_EQ(in.size(), n_, "keisan: BlockJacobiPreconditioner::apply input size mismatch");
            KEISAN_CHECK_SIZE_EQ(out.size(), n_, "keisan: BlockJacobiPreconditioner::apply output size mismatch");
            if (n_ == 0) return;

            const std::size_t bs = block_size_;
            const bool exact_inplace = (bs == 1)
                && (static_cast<const void*>(in.data()) == static_cast<const void*>(out.data()))
                && std::is_same_v<std::remove_cv_t<VecInT>, std::remove_cv_t<VecOutT>>;

#if !defined(KEISAN_NO_CHECKS)
            if (!exact_inplace && detail::memory_ranges_overlap(in.data(), n_ * sizeof(VecInT), out.data(), n_ * sizeof(VecOutT))) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: BlockJacobiPreconditioner::apply input and output must not alias");
            }
#endif

            if (exact_inplace) {
                apply_impl<false, VecInT, VecOutT>(in.data(), out.data());
            } else {
                apply_impl<true, VecInT, VecOutT>(in.data(), out.data());
            }
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void operator()(std::span<VecInT> in, std::span<VecOutT> out) const {
            apply(in, out);
        }

        [[nodiscard]] std::size_t size() const noexcept { return n_; }
        [[nodiscard]] std::size_t block_size() const noexcept { return block_size_; }
        [[nodiscard]] std::size_t num_blocks() const noexcept { return num_blocks_; }
        [[nodiscard]] const aligned_vector<T>& inv_blocks() const noexcept { return inv_blocks_; }
        [[nodiscard]] std::span<const T> inv_blocks_span() const noexcept {
            return std::span<const T>(inv_blocks_.data(), inv_blocks_.size());
        }
        [[nodiscard]] std::size_t singular_blocks() const noexcept { return singular_blocks_; }
        [[nodiscard]] std::size_t non_finite_blocks() const noexcept { return non_finite_blocks_; }
        [[nodiscard]] bool has_singular_blocks() const noexcept { return singular_blocks_ > 0; }
        [[nodiscard]] bool has_non_finite_blocks() const noexcept { return non_finite_blocks_ > 0; }
        [[nodiscard]] PreconditionerStatus status() const noexcept {
            if (!initialized_) return PreconditionerStatus::uninitialized;
            if (non_finite_blocks_ > 0) return PreconditionerStatus::non_finite;
            if (singular_blocks_ > 0) return PreconditionerStatus::singular;
            return PreconditionerStatus::ok;
        }

    private:
        template<bool Restrict, typename VecInT, typename VecOutT>
        void apply_impl(
            std::conditional_t<Restrict, const VecInT* KEISAN_RESTRICT, const VecInT*> x,
            std::conditional_t<Restrict, VecOutT* KEISAN_RESTRICT, VecOutT*> y
        ) const noexcept {
            const T* KEISAN_RESTRICT blks = inv_blocks_.data();
            if constexpr (Restrict) {
                KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), x, n_ * sizeof(VecInT));
            }
            KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), blks, inv_blocks_.size() * sizeof(T));
            const std::size_t bs = block_size_;
            auto apply_block = [&](std::size_t b) noexcept {
                if constexpr (!Restrict) {
                    // exact_inplace only happens when block_size_ == 1
                    y[b] = static_cast<VecOutT>(blks[b]) * static_cast<VecOutT>(x[b]);
                } else {
                    const std::size_t base = b * bs;
                    const T* KEISAN_RESTRICT blk = blks + b * bs * bs;
                    for (std::size_t r = 0; r < bs; ++r) {
                        VecOutT sum{0};
                        const T* KEISAN_RESTRICT row = blk + r * bs;
                        for (std::size_t c = 0; c < bs; ++c) {
                            sum += static_cast<VecOutT>(row[c]) * static_cast<VecOutT>(x[base + c]);
                        }
                        y[base + r] = sum;
                    }
                }
            };

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel for schedule(static) if(num_blocks_ >= 1024)
            for (std::ptrdiff_t b_signed = 0; b_signed < static_cast<std::ptrdiff_t>(num_blocks_); ++b_signed) {
                apply_block(static_cast<std::size_t>(b_signed));
            }
#else
            for (std::size_t b = 0; b < num_blocks_; ++b) {
                apply_block(b);
            }
#endif
        }
        std::size_t n_ = 0;
        std::size_t block_size_ = 0;
        std::size_t num_blocks_ = 0;
        std::size_t singular_blocks_ = 0;
        std::size_t non_finite_blocks_ = 0;
        bool initialized_ = false;
        aligned_vector<T> inv_blocks_;
    };

    template<typename T, typename IndexT = std::size_t>
    class Ilu0Preconditioner {
    public:
        using value_type = T;
        using index_type = IndexT;
        using size_type = std::size_t;

        Ilu0Preconditioner() noexcept = default;

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        explicit Ilu0Preconditioner(CsrMatrixView<MatT, IndexT> A) {
            setup(A);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        explicit Ilu0Preconditioner(const CsrMatrix<MatT, IndexT>& A) {
            setup(A.view());
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void analyze(CsrMatrixView<MatT, IndexT> A) {
            stage_ = Stage::uninitialized;
            singular_diagonals_ = 0;
            non_finite_entries_ = 0;
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: Ilu0Preconditioner requires a square matrix");
            const std::size_t n = A.rows();
            if (n == 0) {
                n_ = 0;
                expected_a_nnz_ = 0;
                row_ptr_.assign(1, IndexT{0});
                col_idx_.clear();
                diag_idx_.clear();
                a_to_lu_.clear();
                col_marker_.clear();
                orig_row_ptr_.assign(1, IndexT{0});
                orig_col_idx_.clear();
                lu_vals_.clear();
                stage_ = Stage::analyzed;
                return;
            }

            const IndexT* a_row_ptr = A.row_ptr();
            const IndexT* a_col_idx = A.col_idx();
            const std::size_t validated_nnz = detail::validate_csr_row_ptr(n, a_row_ptr);
            if (validated_nnz > 0 && a_col_idx == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner null col_idx for nnz > 0");
            }
            detail::validate_csr_col_idx(validated_nnz, A.cols(), a_col_idx);

            const std::size_t row_ptr_len = detail::checked_add_size(
                n, 1, "keisan: Ilu0Preconditioner row_ptr size overflow");
            const std::size_t reserve_size = detail::checked_add_size(
                validated_nnz, n, "keisan: Ilu0Preconditioner storage size overflow");

            aligned_vector<IndexT> row_ptr(row_ptr_len, IndexT{0});
            aligned_vector<IndexT> col_idx;
            aligned_vector<IndexT> diag_idx(n, IndexT{0});
            aligned_vector<IndexT> a_to_lu(validated_nnz, IndexT{0});
            aligned_vector<IndexT> col_marker(n, kInvalidIndex);
            aligned_vector<IndexT> orig_row_ptr(a_row_ptr, a_row_ptr + row_ptr_len);
            aligned_vector<IndexT> orig_col_idx;
            if (validated_nnz > 0) {
                orig_col_idx.assign(a_col_idx, a_col_idx + validated_nnz);
            }

            constexpr std::size_t kMaxValidPos = static_cast<std::size_t>(kInvalidIndex);
            col_idx.reserve(reserve_size);

            for (std::size_t r = 0; r < n; ++r) {
                const std::size_t r_start = static_cast<std::size_t>(a_row_ptr[r]);
                const std::size_t r_end = static_cast<std::size_t>(a_row_ptr[r + 1]);
                const std::size_t lu_row_start = col_idx.size();
                if (lu_row_start >= kMaxValidPos) {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: Ilu0Preconditioner IndexT capacity exceeded");
                }
                row_ptr[r] = static_cast<IndexT>(lu_row_start);

                bool has_diag = false;
                for (std::size_t k = r_start; k < r_end; ++k) {
                    const IndexT raw_c = a_col_idx[k];
                    if (raw_c < IndexT{0} || static_cast<std::size_t>(raw_c) >= n) {
                        KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: Ilu0Preconditioner column index out of range");
                    }
                    const std::size_t c = static_cast<std::size_t>(raw_c);
                    if (col_marker[c] == kInvalidIndex) {
                        col_marker[c] = IndexT{1};
                        if (col_idx.size() >= kMaxValidPos) {
                            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: Ilu0Preconditioner IndexT capacity exceeded");
                        }
                        col_idx.push_back(static_cast<IndexT>(c));
                        if (c == r) has_diag = true;
                    }
                }
                if (!has_diag) {
                    if (col_idx.size() >= kMaxValidPos) {
                        KEISAN_THROW_OR_ABORT(std::length_error, "keisan: Ilu0Preconditioner IndexT capacity exceeded");
                    }
                    col_idx.push_back(static_cast<IndexT>(r));
                }

                const std::size_t lu_row_end = col_idx.size();
                std::sort(
                    col_idx.begin() + static_cast<std::ptrdiff_t>(lu_row_start),
                    col_idx.begin() + static_cast<std::ptrdiff_t>(lu_row_end)
                );

                // Reset markers for row r
                for (std::size_t k = r_start; k < r_end; ++k) {
                    col_marker[static_cast<std::size_t>(a_col_idx[k])] = kInvalidIndex;
                }

                auto row_begin_it = col_idx.begin() + static_cast<std::ptrdiff_t>(lu_row_start);
                auto row_end_it = col_idx.begin() + static_cast<std::ptrdiff_t>(lu_row_end);
                auto diag_it = std::lower_bound(row_begin_it, row_end_it, static_cast<IndexT>(r));
                diag_idx[r] = static_cast<IndexT>(static_cast<std::size_t>(diag_it - col_idx.begin()));

                for (std::size_t k = r_start; k < r_end; ++k) {
                    auto it = std::lower_bound(row_begin_it, row_end_it, a_col_idx[k]);
                    a_to_lu[k] = static_cast<IndexT>(static_cast<std::size_t>(it - col_idx.begin()));
                }
            }
            row_ptr[n] = static_cast<IndexT>(col_idx.size());
            aligned_vector<T> lu_vals(col_idx.size(), T{0});

            n_ = n;
            expected_a_nnz_ = validated_nnz;
            row_ptr_.swap(row_ptr);
            col_idx_.swap(col_idx);
            diag_idx_.swap(diag_idx);
            a_to_lu_.swap(a_to_lu);
            col_marker_.swap(col_marker);
            orig_row_ptr_.swap(orig_row_ptr);
            orig_col_idx_.swap(orig_col_idx);
            lu_vals_.swap(lu_vals);
            stage_ = Stage::analyzed;
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void analyze(const CsrMatrix<MatT, IndexT>& A) {
            analyze(A.view());
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void factorize(CsrMatrixView<MatT, IndexT> A) {
            singular_diagonals_ = 0;
            non_finite_entries_ = 0;
            if (stage_ == Stage::uninitialized) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: Ilu0Preconditioner::factorize called before analyze");
            }
            stage_ = Stage::analyzed; // invalidate any previous factorization before recomputation
            KEISAN_CHECK_SIZE_EQ(A.rows(), n_, "keisan: Ilu0Preconditioner::factorize matrix rows mismatch");
            KEISAN_CHECK_SIZE_EQ(A.cols(), n_, "keisan: Ilu0Preconditioner::factorize matrix cols mismatch");
            if (n_ == 0) {
                stage_ = Stage::factorized;
                return;
            }

            const IndexT* a_row_ptr = A.row_ptr();
            const IndexT* a_col_idx = A.col_idx();
            const MatT* a_vals = A.values();
            const std::size_t validated_nnz = detail::validate_csr_row_ptr(n_, a_row_ptr);
            if (validated_nnz != expected_a_nnz_) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner::factorize matrix nnz mismatch");
            }
            if (expected_a_nnz_ > 0 && a_col_idx == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner::factorize null col_idx for nnz > 0");
            }
            if (expected_a_nnz_ > 0 && a_vals == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner::factorize null values for nnz > 0");
            }
            detail::validate_csr_col_idx(expected_a_nnz_, A.cols(), a_col_idx);
            if (!std::equal(orig_row_ptr_.begin(), orig_row_ptr_.end(), a_row_ptr) ||
                !std::equal(orig_col_idx_.begin(), orig_col_idx_.end(), a_col_idx)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner::factorize matrix sparsity pattern does not match analyzed pattern");
            }

            std::fill_n(lu_vals_.data(), lu_vals_.size(), T{0});
            const MatT* KEISAN_RESTRICT a_vals_r = a_vals;
            const IndexT* KEISAN_RESTRICT map = a_to_lu_.data();
            T* KEISAN_RESTRICT lu = lu_vals_.data();
            for (std::size_t k = 0; k < expected_a_nnz_; ++k) {
                lu[static_cast<std::size_t>(map[k])] += static_cast<T>(a_vals_r[k]);
            }

            const IndexT* KEISAN_RESTRICT rptr = row_ptr_.data();
            const IndexT* KEISAN_RESTRICT cidx = col_idx_.data();
            const IndexT* KEISAN_RESTRICT didx = diag_idx_.data();
            IndexT* KEISAN_RESTRICT marker = col_marker_.data();

            for (std::size_t i = 0; i < n_; ++i) {
                const std::size_t row_start = static_cast<std::size_t>(rptr[i]);
                const std::size_t row_end = static_cast<std::size_t>(rptr[i + 1]);
                const std::size_t diag_i = static_cast<std::size_t>(didx[i]);

                for (std::size_t p = row_start; p < row_end; ++p) {
                    marker[static_cast<std::size_t>(cidx[p])] = static_cast<IndexT>(p);
                }

                for (std::size_t p = row_start; p < diag_i; ++p) {
                    const std::size_t k = static_cast<std::size_t>(cidx[p]);
                    const std::size_t k_diag = static_cast<std::size_t>(didx[k]);
                    const T u_kk = lu[k_diag];
                    if (u_kk == T{0}) {
                        lu[p] = T{0};
                        continue;
                    }
                    const T l_ik = lu[p] / u_kk;
                    lu[p] = l_ik;

                    const std::size_t k_end = static_cast<std::size_t>(rptr[k + 1]);
                    for (std::size_t q = k_diag + 1; q < k_end; ++q) {
                        const IndexT pos_ij = marker[static_cast<std::size_t>(cidx[q])];
                        if (pos_ij != kInvalidIndex) {
                            lu[static_cast<std::size_t>(pos_ij)] -= l_ik * lu[q];
                        }
                    }
                }

                for (std::size_t p = row_start; p < row_end; ++p) {
                    marker[static_cast<std::size_t>(cidx[p])] = kInvalidIndex;
                }

                if (lu[diag_i] == T{0}) {
                    lu[diag_i] = T{1};
                    ++singular_diagonals_;
                }
            }
            for (std::size_t i = 0; i < lu_vals_.size(); ++i) {
                const T val = lu_vals_[i];
                if constexpr (detail::is_complex_v<T>) {
                    if (!std::isfinite(std::real(val)) || !std::isfinite(std::imag(val))) {
                        ++non_finite_entries_;
                    }
                } else {
                    if (!std::isfinite(val)) {
                        ++non_finite_entries_;
                    }
                }
            }
            stage_ = Stage::factorized;
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void factorize(const CsrMatrix<MatT, IndexT>& A) {
            factorize(A.view());
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void update(CsrMatrixView<MatT, IndexT> A) {
            factorize(A);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void update(const CsrMatrix<MatT, IndexT>& A) {
            factorize(A.view());
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(CsrMatrixView<MatT, IndexT> A) {
            analyze(A);
            factorize(A);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(const CsrMatrix<MatT, IndexT>& A) {
            setup(A.view());
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void apply(std::span<VecInT> in, std::span<VecOutT> out) const {
            if (stage_ != Stage::factorized) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: Ilu0Preconditioner::apply called before analyze/factorize");
            }
            KEISAN_CHECK_SIZE_EQ(in.size(), n_, "keisan: Ilu0Preconditioner::apply input size mismatch");
            KEISAN_CHECK_SIZE_EQ(out.size(), n_, "keisan: Ilu0Preconditioner::apply output size mismatch");
            if (n_ == 0) return;

            [[maybe_unused]] const bool exact_inplace =
                (static_cast<const void*>(in.data()) == static_cast<const void*>(out.data()))
                && std::is_same_v<std::remove_cv_t<VecInT>, std::remove_cv_t<VecOutT>>;
#if !defined(KEISAN_NO_CHECKS)
            if (!exact_inplace && detail::memory_ranges_overlap(in.data(), n_ * sizeof(VecInT), out.data(), n_ * sizeof(VecOutT))) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner::apply input and output must not partially overlap");
            }
#endif

            const VecInT* x = in.data();
            VecOutT* y = out.data();
            const IndexT* KEISAN_RESTRICT rptr = row_ptr_.data();
            const IndexT* KEISAN_RESTRICT cidx = col_idx_.data();
            const IndexT* KEISAN_RESTRICT didx = diag_idx_.data();
            const T* KEISAN_RESTRICT lu = lu_vals_.data();

            KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), lu, lu_vals_.size() * sizeof(T));
            KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), rptr, row_ptr_.size() * sizeof(IndexT));
            KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), cidx, col_idx_.size() * sizeof(IndexT));
            KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), didx, diag_idx_.size() * sizeof(IndexT));
            if (!exact_inplace) {
                KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), x, n_ * sizeof(VecInT));
            }

            // Forward substitution: L * y = x (unit diagonal on L)
            for (std::size_t i = 0; i < n_; ++i) {
                const std::size_t row_start = static_cast<std::size_t>(rptr[i]);
                const std::size_t diag_i = static_cast<std::size_t>(didx[i]);
                VecOutT sum = static_cast<VecOutT>(x[i]);
                for (std::size_t p = row_start; p < diag_i; ++p) {
                    sum -= static_cast<VecOutT>(lu[p]) * y[static_cast<std::size_t>(cidx[p])];
                }
                y[i] = sum;
            }

            // Backward substitution: U * out = y
            for (std::size_t i = n_; i-- > 0;) {
                const std::size_t diag_i = static_cast<std::size_t>(didx[i]);
                const std::size_t row_end = static_cast<std::size_t>(rptr[i + 1]);
                VecOutT sum = y[i];
                for (std::size_t p = diag_i + 1; p < row_end; ++p) {
                    sum -= static_cast<VecOutT>(lu[p]) * y[static_cast<std::size_t>(cidx[p])];
                }
                y[i] = sum / static_cast<VecOutT>(lu[diag_i]);
            }
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void operator()(std::span<VecInT> in, std::span<VecOutT> out) const {
            apply(in, out);
        }

        [[nodiscard]] std::size_t size() const noexcept { return n_; }
        [[nodiscard]] std::size_t nnz() const noexcept { return lu_vals_.size(); }
        [[nodiscard]] const aligned_vector<T>& lu_values() const noexcept { return lu_vals_; }
        [[nodiscard]] std::span<const T> lu_values_span() const noexcept {
            return std::span<const T>(lu_vals_.data(), lu_vals_.size());
        }
        [[nodiscard]] bool is_analyzed() const noexcept { return stage_ != Stage::uninitialized; }
        [[nodiscard]] bool is_factorized() const noexcept { return stage_ == Stage::factorized; }
        [[nodiscard]] std::size_t singular_diagonals() const noexcept { return singular_diagonals_; }
        [[nodiscard]] std::size_t non_finite_entries() const noexcept { return non_finite_entries_; }
        [[nodiscard]] bool has_singular_diagonals() const noexcept { return singular_diagonals_ > 0; }
        [[nodiscard]] bool has_non_finite_entries() const noexcept { return non_finite_entries_ > 0; }
        [[nodiscard]] PreconditionerStatus status() const noexcept {
            if (stage_ != Stage::factorized) return PreconditionerStatus::uninitialized;
            if (non_finite_entries_ > 0) return PreconditionerStatus::non_finite;
            if (singular_diagonals_ > 0) return PreconditionerStatus::singular;
            return PreconditionerStatus::ok;
        }

    private:
        enum class Stage : unsigned char {
            uninitialized = 0,
            analyzed,
            factorized
        };

        static constexpr IndexT kInvalidIndex = std::numeric_limits<IndexT>::max();

        std::size_t n_ = 0;
        std::size_t expected_a_nnz_ = 0;
        Stage stage_ = Stage::uninitialized;
        std::size_t singular_diagonals_ = 0;
        std::size_t non_finite_entries_ = 0;
        aligned_vector<IndexT> row_ptr_;
        aligned_vector<IndexT> col_idx_;
        aligned_vector<IndexT> diag_idx_;
        aligned_vector<IndexT> a_to_lu_;
        aligned_vector<IndexT> col_marker_;
        aligned_vector<IndexT> orig_row_ptr_;
        aligned_vector<IndexT> orig_col_idx_;
        aligned_vector<T> lu_vals_;
    };

} // namespace keisan
