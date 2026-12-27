// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Precondition: src_ptr != NULL, dst_ptr != NULL, non-aliasing, src_len == dst_len.
void cutlass_f32_to_e4m3_base(const uint32_t *src_ptr, size_t src_len,
                              uint8_t *dst_ptr, size_t dst_len);

// Precondition: src_ptr != NULL, dst_ptr != NULL, non-aliasing, src_len == dst_len.
void cutlass_f32_to_e4m3_opt(const uint32_t *src_ptr, size_t src_len,
                             uint8_t *dst_ptr, size_t dst_len);

// Precondition: src_ptr != NULL, dst_ptr != NULL, non-aliasing, src_len == dst_len.
void cutlass_f32_to_e5m2_base(const uint32_t *src_ptr, size_t src_len,
                              uint8_t *dst_ptr, size_t dst_len);

// Precondition: src_ptr != NULL, dst_ptr != NULL, non-aliasing, src_len == dst_len.
void cutlass_f32_to_e5m2_opt(const uint32_t *src_ptr, size_t src_len,
                             uint8_t *dst_ptr, size_t dst_len);

#ifdef __cplusplus
}
#endif
