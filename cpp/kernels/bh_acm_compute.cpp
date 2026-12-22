// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_p = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(4);
    constexpr uint32_t W_t = get_compile_time_arg_val(5);
    constexpr uint32_t r_img_end = get_compile_time_arg_val(6);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(7);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    compute_kernel_hw_startup(cb_p, cb_g, cb_out);

    constexpr uint32_t CHUNK = 8;
    uint32_t loaded_seg = 99;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t seg = (r < r_img_end) ? 0 : ((r < r_ref_end) ? 1 : 2);
        if (seg != loaded_seg) {
            if (loaded_seg != 99) {
                cb_pop_front(cb_g, W_t);
            }
            cb_wait_front(cb_g, W_t);
            loaded_seg = seg;
        }
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_wait_front(cb_p, n);
            cb_reserve_back(cb_tmp, n);
            mul_init(cb_p, cb_g);
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                mul_tiles(cb_p, cb_g, i, c + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_tmp);
            }
            tile_regs_release();
            cb_pop_front(cb_p, n);
            cb_push_back(cb_tmp, n);

            cb_wait_front(cb_x, n);
            cb_wait_front(cb_tmp, n);
            cb_reserve_back(cb_out, n);
            add_init(cb_x, cb_tmp);
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) {
                add_tiles(cb_x, cb_tmp, i, i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_pop_front(cb_x, n);
            cb_pop_front(cb_tmp, n);
            cb_push_back(cb_out, n);
        }
    }
    if (loaded_seg != 99) {
        cb_pop_front(cb_g, W_t);
    }
}
