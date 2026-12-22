// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t S_addr   = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t h        = get_arg_val<uint32_t>(2);

    constexpr auto S_args   = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<S_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_S_out    = tt::CBIndex::c_20;
    constexpr uint32_t cb_out_bf16 = tt::CBIndex::c_21;

    constexpr uint32_t f32_tile_bytes  = 4096;
    constexpr uint32_t bf16_tile_bytes = 2048;

    const auto S_acc   = TensorAccessor(S_args,   S_addr,   f32_tile_bytes);
    const auto out_acc = TensorAccessor(out_args, out_addr, bf16_tile_bytes);

    // Stream S_new back in-place row-by-row (4 rows x 4 tiles = 16 tiles)
    for (uint32_t r = 0; r < 4; ++r) {
        cb_wait_front(cb_S_out, 4);
        uint32_t l1_addr = get_read_ptr(cb_S_out);
        for (uint32_t c = 0; c < 4; ++c) {
            noc_async_write_tile(h * 16 + r * 4 + c, S_acc, l1_addr + c * f32_tile_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_S_out, 4);
    }

    // Write 4 BF16 output tiles directly to out_bf16[4*h .. 4*h + 3]
    cb_wait_front(cb_out_bf16, 4);
    uint32_t out_l1 = get_read_ptr(cb_out_bf16);
    for (uint32_t c = 0; c < 4; ++c) {
        noc_async_write_tile(4 * h + c, out_acc, out_l1 + c * bf16_tile_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out_bf16, 4);
}
