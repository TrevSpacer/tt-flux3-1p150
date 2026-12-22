// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out_xc = get_compile_time_arg_val(1);
    constexpr uint32_t W_t = get_compile_time_arg_val(2);
    constexpr uint32_t BATCH = get_compile_time_arg_val(3);
    constexpr auto ox_args = TensorAccessorArgs<4>();
    constexpr auto oxc_args = TensorAccessorArgs<ox_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t ox_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t oxc_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t tb_ox = get_tile_size(cb_out_x);
    const uint32_t tb_oxc = get_tile_size(cb_out_xc);
    const auto ox_acc = TensorAccessor(ox_args, ox_addr, tb_ox);
    const auto oxc_acc = TensorAccessor(oxc_args, oxc_addr, tb_oxc);

    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_out_x, BATCH);
            uint32_t lout = get_read_ptr(cb_out_x);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_write_tile(row_base + c + i, ox_acc, lout);
                lout += tb_ox;
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out_x, BATCH);
        }
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_out_xc, BATCH);
            uint32_t lout = get_read_ptr(cb_out_xc);
            for (uint32_t i = 0; i < BATCH; ++i) {
                noc_async_write_tile(row_base + c + i, oxc_acc, lout);
                lout += tb_oxc;
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out_xc, BATCH);
        }
    }
}
