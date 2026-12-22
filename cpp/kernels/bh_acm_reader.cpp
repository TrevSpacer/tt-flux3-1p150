// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_p = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr uint32_t r_img_end = get_compile_time_arg_val(4);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto p_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t tile_bytes = get_tile_size(cb_x);

    const auto x_acc = TensorAccessor(x_args, x_addr, tile_bytes);
    const auto p_acc = TensorAccessor(p_args, p_addr, tile_bytes);
    const auto g_acc = TensorAccessor(g_args, g_addr, tile_bytes);

    constexpr uint32_t CHUNK = 8;
    uint32_t loaded_seg = 99;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t seg = (r < r_img_end) ? 0 : ((r < r_ref_end) ? 1 : 2);
        if (seg != loaded_seg) {
            cb_reserve_back(cb_g, W_t);
            uint32_t lg = get_write_ptr(cb_g);
            uint32_t base = seg * W_t;
            for (uint32_t c = 0; c < W_t; ++c) {
                noc_async_read_tile(base + c, g_acc, lg);
                lg += tile_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(cb_g, W_t);
            loaded_seg = seg;
        }
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_reserve_back(cb_x, n);
            cb_reserve_back(cb_p, n);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lp = get_write_ptr(cb_p);
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t tidx = row_base + c + i;
                noc_async_read_tile(tidx, x_acc, lx);
                noc_async_read_tile(tidx, p_acc, lp);
                lx += tile_bytes;
                lp += tile_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, n);
            cb_push_back(cb_p, n);
        }
    }
}
