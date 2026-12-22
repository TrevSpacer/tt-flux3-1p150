// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(3);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(4);
    constexpr uint32_t cb_mean = get_compile_time_arg_val(5);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(6);
    constexpr uint32_t cb_xc = get_compile_time_arg_val(7);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(8);
    constexpr uint32_t cb_out = get_compile_time_arg_val(9);
    constexpr uint32_t W_t = get_compile_time_arg_val(10);
    constexpr uint32_t r_img_end = get_compile_time_arg_val(11);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(12);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(13);
    constexpr uint32_t cb_norm = get_compile_time_arg_val(14);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    compute_kernel_hw_startup(cb_x, cb_sc, cb_mean);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eps, 1);

    constexpr uint32_t CHUNK = 4;
    uint32_t loaded_seg = 99;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t seg = (r < r_img_end) ? 0 : ((r < r_ref_end) ? 1 : 2);
        if (seg != loaded_seg) {
            if (loaded_seg != 99) {
                cb_pop_front(cb_w, W_t);
                cb_pop_front(cb_b, W_t);
            }
            cb_wait_front(cb_w, W_t);
            cb_wait_front(cb_b, W_t);
            loaded_seg = seg;
        }
        cb_wait_front(cb_x, W_t);

        reconfig_data_format(cb_sc, cb_x);
        pack_reconfig_data_format(cb_mean);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_x, cb_sc, cb_mean);
        cb_reserve_back(cb_mean, 1);
        tile_regs_acquire();
        for (uint32_t c = 0; c < W_t; ++c) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_x, cb_sc, c, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mean);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_mean, 1);
        cb_wait_front(cb_mean, 1);

        reconfig_data_format(cb_x, cb_mean);
        pack_reconfig_data_format(cb_xc);
        sub_bcast_cols_init(cb_x, cb_mean);
        cb_reserve_back(cb_xc, W_t);
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                sub_tiles_bcast_cols(cb_x, cb_mean, c + i, 0, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                pack_tile(i, cb_xc);
            }
            tile_regs_release();
        }
        cb_push_back(cb_xc, W_t);
        cb_pop_front(cb_x, W_t);
        cb_pop_front(cb_mean, 1);
        cb_wait_front(cb_xc, W_t);

        uint32_t cur_sum_cb = cb_rstd;
        uint32_t nxt_sum_cb = cb_mean;
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            reconfig_data_format(cb_xc, cb_xc);
            pack_reconfig_data_format(cb_tmp);
            mul_init(cb_xc, cb_xc);
            cb_reserve_back(cb_tmp, CHUNK);
            tile_regs_acquire();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                mul_tiles(cb_xc, cb_xc, c + i, c + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                pack_tile(i, cb_tmp);
            }
            tile_regs_release();
            cb_push_back(cb_tmp, CHUNK);
            cb_wait_front(cb_tmp, CHUNK);

            uint32_t red_dst = (c == 0) ? cur_sum_cb : cb_acc;
            reconfig_data_format(cb_sc, cb_tmp);
            pack_reconfig_data_format(red_dst);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_sc, red_dst);
            cb_reserve_back(red_dst, 1);
            tile_regs_acquire();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_sc, i, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, red_dst);
            tile_regs_release();
            reduce_uninit();
            cb_pop_front(cb_tmp, CHUNK);
            cb_push_back(red_dst, 1);

            if (c > 0) {
                cb_wait_front(cur_sum_cb, 1);
                cb_wait_front(cb_acc, 1);
                reconfig_data_format(cur_sum_cb, cb_acc);
                pack_reconfig_data_format(nxt_sum_cb);
                add_init(cur_sum_cb, cb_acc);
                cb_reserve_back(nxt_sum_cb, 1);
                tile_regs_acquire();
                add_tiles(cur_sum_cb, cb_acc, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, nxt_sum_cb);
                tile_regs_release();
                cb_pop_front(cur_sum_cb, 1);
                cb_pop_front(cb_acc, 1);
                cb_push_back(nxt_sum_cb, 1);
                uint32_t swp = cur_sum_cb;
                cur_sum_cb = nxt_sum_cb;
                nxt_sum_cb = swp;
            }
        }

        cb_wait_front(cur_sum_cb, 1);
        reconfig_data_format(cur_sum_cb, cb_eps);
        pack_reconfig_data_format(nxt_sum_cb);
        add_init(cur_sum_cb, cb_eps);
        cb_reserve_back(nxt_sum_cb, 1);
        tile_regs_acquire();
        add_tiles(cur_sum_cb, cb_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, nxt_sum_cb);
        tile_regs_release();
        cb_pop_front(cur_sum_cb, 1);
        cb_push_back(nxt_sum_cb, 1);
        cb_wait_front(nxt_sum_cb, 1);

        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            reconfig_data_format(cb_xc, nxt_sum_cb);
            pack_reconfig_data_format(cb_tmp);
            mul_bcast_cols_init(cb_xc, nxt_sum_cb);
            cb_reserve_back(cb_tmp, CHUNK);
            tile_regs_acquire();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                mul_tiles_bcast_cols(cb_xc, nxt_sum_cb, c + i, 0, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                pack_tile(i, cb_tmp);
            }
            tile_regs_release();
            cb_push_back(cb_tmp, CHUNK);
            cb_wait_front(cb_tmp, CHUNK);

            reconfig_data_format(cb_tmp, cb_w);
            pack_reconfig_data_format(cb_norm);
            mul_init(cb_tmp, cb_w);
            cb_reserve_back(cb_norm, CHUNK);
            tile_regs_acquire();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                mul_tiles(cb_tmp, cb_w, i, c + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                pack_tile(i, cb_norm);
            }
            tile_regs_release();
            cb_pop_front(cb_tmp, CHUNK);
            cb_push_back(cb_norm, CHUNK);
            cb_wait_front(cb_norm, CHUNK);

            reconfig_data_format(cb_norm, cb_b);
            pack_reconfig_data_format(cb_out);
            add_init(cb_norm, cb_b);
            cb_reserve_back(cb_out, CHUNK);
            tile_regs_acquire();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                add_tiles(cb_norm, cb_b, i, c + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < CHUNK; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_pop_front(cb_norm, CHUNK);
            cb_push_back(cb_out, CHUNK);
        }
        cb_pop_front(cb_xc, W_t);
        cb_pop_front(nxt_sum_cb, 1);
    }
    if (loaded_seg != 99) {
        cb_pop_front(cb_w, W_t);
        cb_pop_front(cb_b, W_t);
    }
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
