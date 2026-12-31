#include <cstddef>
#include <cstdint>

extern "C" {

void __ESBMC_assume(bool);
void __ESBMC_assert(bool, const char*);

bool nondet_bool(void);
unsigned char nondet_uchar(void);
int nondet_int(void);
unsigned int nondet_uint(void);
long nondet_long(void);
unsigned long nondet_ulong(void);

void __VERIFIER_error(void) {
    __ESBMC_assert(false, "__VERIFIER_error");
    __builtin_unreachable();
}

void __VERIFIER_assume(int cond) {
    __ESBMC_assume(cond != 0);
}

std::size_t nd_size_t(void) {
    return static_cast<std::size_t>(nondet_ulong());
}

std::size_t nd_size(void) {
    return static_cast<std::size_t>(nondet_ulong());
}

#ifdef KEISAN_ESBMC_ND_BOOL_INT
int nd_bool(void) {
    return nondet_bool() ? 1 : 0;
}
#else
bool nd_bool(void) {
    return nondet_bool();
}
#endif

int nd_int(void) {
    return nondet_int();
}

std::int32_t nd_i32(void) {
    return static_cast<std::int32_t>(nondet_int());
}

std::uint32_t nd_u32(void) {
    return static_cast<std::uint32_t>(nondet_uint());
}

std::uint32_t nd_uint32_t(void) {
    return static_cast<std::uint32_t>(nondet_uint());
}

std::int64_t nd_i64(void) {
    return static_cast<std::int64_t>(nondet_long());
}

std::int64_t nd_int64_t(void) {
    return static_cast<std::int64_t>(nondet_long());
}

std::ptrdiff_t nd_ptrdiff_t(void) {
    return static_cast<std::ptrdiff_t>(nondet_long());
}

std::ptrdiff_t nd_ptrdiff(void) {
    return static_cast<std::ptrdiff_t>(nondet_long());
}

std::uint64_t nd_u64(void) {
    return static_cast<std::uint64_t>(nondet_ulong());
}

std::uint64_t nd_uint64_t(void) {
    return static_cast<std::uint64_t>(nondet_ulong());
}

std::uint8_t nd_u8(void) {
    return static_cast<std::uint8_t>(nondet_uchar());
}

std::uintptr_t nd_uptr(void) {
    return static_cast<std::uintptr_t>(nondet_ulong());
}

std::uintptr_t nd_uintptr_t(void) {
    return static_cast<std::uintptr_t>(nondet_ulong());
}

}  // extern "C"
