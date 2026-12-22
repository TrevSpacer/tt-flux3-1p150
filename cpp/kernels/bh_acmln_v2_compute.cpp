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
    constexpr uint32_t cb_g = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_x = get_compile_time_arg_val(3);
    constexpr uint32_t cb_p = get_compile_time_arg_val(4);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(5);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(6);
    constexpr uint32_t cb_mean = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(8);
    constexpr uint32_t cb_acc = get_compile_time_arg_val(9);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(10);
    constexpr uint32_t cb_norm = get_compile_time_arg_val(11);
    constexpr uint32_t cb_xnew = get_compile_time_arg_val(12);
    constexpr uint32_t cb_xc = get_compile_time_arg_val(13);
    constexpr uint32_t cb_out_x = get_compile_time_arg_val(14);
    constexpr uint32_t cb_out_xc = get_compile_time_arg_val(15);
    constexpr uint32_t W_t = get_compile_time_arg_val(16);
    constexpr uint32_t r_img_end = get_compile_time_arg_val(17);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(18);
    constexpr uint32_t BATCH = get_compile_time_arg_val(19);

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    compute_kernel_hw_startup(cb_p, cb_g, cb_tmp);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eps, 1);

    constexpr uint32_t DST = 4;
    uint32_t loaded_seg = 99;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t seg = (r < r_img_end) ? 0 : ((r < r_ref_end) ? 1 : 2);
        if (seg != loaded_seg) {
            if (loaded_seg != 99) {
                cb_pop_front(cb_g, W_t);
                cb_pop_front(cb_w, W_t);
                cb_pop_front(cb_b, W_t);
            }
            cb_wait_front(cb_g, W_t);
            cb_wait_front(cb_w, W_t);
            cb_wait_front(cb_b, W_t);
            loaded_seg = seg;
        }

        // 1. Fused addcmul: x_new = x + p * g -> cb_out_x AND cb_xnew (stays in L1!)
        cb_reserve_back(cb_xnew, W_t);
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_wait_front(cb_p, BATCH);
            reconfig_data_format(cb_p, cb_g);
            pack_reconfig_data_format(cb_tmp);
            mul_init(cb_p, cb_g);
            cb_reserve_back(cb_tmp, BATCH);
            for (uint32_t b = 0; b < BATCH; b += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_p, cb_g, b + i, c + b + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_tmp);
                tile_regs_release();
            }
            cb_pop_front(cb_p, BATCH);
            cb_push_back(cb_tmp, BATCH);

            cb_wait_front(cb_x, BATCH);
            cb_wait_front(cb_tmp, BATCH);
            cb_reserve_back(cb_out_x, BATCH);
            reconfig_data_format(cb_x, cb_tmp);
            pack_reconfig_data_format(cb_out_x);
            add_init(cb_x, cb_tmp);
            for (uint32_t b = 0; b < BATCH; b += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) add_tiles(cb_x, cb_tmp, b + i, b + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) {
                    pack_tile(i, cb_xnew);
                    pack_tile(i, cb_out_x);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_x, BATCH);
            cb_pop_front(cb_tmp, BATCH);
            cb_push_back(cb_out_x, BATCH);
        }
        cb_push_back(cb_xnew, W_t);
        cb_wait_front(cb_xnew, W_t);

        // 2. Mean(x_new) in FP32
        reconfig_data_format(cb_sc, cb_xnew);
        pack_reconfig_data_format(cb_mean);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_xnew, cb_sc, cb_mean);
        cb_reserve_back(cb_mean, 1);
        tile_regs_acquire();
        for (uint32_t c = 0; c < W_t; ++c) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_xnew, cb_sc, c, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mean);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_mean, 1);
        cb_wait_front(cb_mean, 1);

        // 3. xc = x_new - mean -> cb_xc (FP32)
        reconfig_data_format(cb_xnew, cb_mean);
        pack_reconfig_data_format(cb_xc);
        sub_bcast_cols_init(cb_xnew, cb_mean);
        cb_reserve_back(cb_xc, W_t);
        for (uint32_t c = 0; c < W_t; c += DST) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < DST; ++i) sub_tiles_bcast_cols(cb_xnew, cb_mean, c + i, 0, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_xc);
            tile_regs_release();
        }
        cb_push_back(cb_xc, W_t);
        cb_pop_front(cb_xnew, W_t);
        cb_pop_front(cb_mean, 1);
        cb_wait_front(cb_xc, W_t);

        // 4. FAST Variance via L1 packer acc: accumulate ALL W_t tiles of xc^2 into cb_acc[0] in ONE loop!
        reconfig_data_format(cb_xc, cb_xc);
        pack_reconfig_data_format(cb_acc);
        PACK((llk_pack_reconfig_l1_acc(0)));
        mul_init(cb_xc, cb_xc);
        cb_reserve_back(cb_acc, 1);
        for (uint32_t c = 0; c < W_t; c += DST) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_xc, cb_xc, c + i, c + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < DST; ++i) {
                pack_tile<true>(i, cb_acc, 0);
                if (c == 0 && i == 0) {
                    PACK((llk_pack_reconfig_l1_acc(1)));
                }
            }
            tile_regs_release();
        }
        PACK((llk_pack_reconfig_l1_acc(0)));
        cb_push_back(cb_acc, 1);
        cb_wait_front(cb_acc, 1);

        // Single-tile row reduce * (1/D) -> cb_mean[0], then +eps + rsqrt -> cb_rstd[0]!
        reconfig_data_format(cb_sc, cb_acc);
        pack_reconfig_data_format(cb_mean);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, cb_mean);
        cb_reserve_back(cb_mean, 1);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_acc, cb_sc, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mean);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_acc, 1);
        cb_push_back(cb_mean, 1);
        cb_wait_front(cb_mean, 1);

        reconfig_data_format(cb_mean, cb_eps);
        pack_reconfig_data_format(cb_rstd);
        add_init(cb_mean, cb_eps);
        cb_reserve_back(cb_rstd, 1);
        tile_regs_acquire();
        add_tiles(cb_mean, cb_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_pop_front(cb_mean, 1);
        cb_push_back(cb_rstd, 1);
        cb_wait_front(cb_rstd, 1);

        // 5. Affine: ((xc * rstd) * w + b) -> cb_out_xc in BATCH=8 chunks
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            reconfig_data_format(cb_xc, cb_rstd);
            pack_reconfig_data_format(cb_tmp);
            mul_bcast_cols_init(cb_xc, cb_rstd);
            cb_reserve_back(cb_tmp, BATCH);
            for (uint32_t b = 0; b < BATCH; b += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) mul_tiles_bcast_cols(cb_xc, cb_rstd, c + b + i, 0, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_tmp);
                tile_regs_release();
            }
            cb_push_back(cb_tmp, BATCH);
            cb_wait_front(cb_tmp, BATCH);

            reconfig_data_format(cb_tmp, cb_w);
            pack_reconfig_data_format(cb_norm);
            mul_init(cb_tmp, cb_w);
            cb_reserve_back(cb_norm, BATCH);
            for (uint32_t b = 0; b < BATCH; b += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_tmp, cb_w, b + i, c + b + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_norm);
                tile_regs_release();
            }
            cb_pop_front(cb_tmp, BATCH);
            cb_push_back(cb_norm, BATCH);
            cb_wait_front(cb_norm, BATCH);

            reconfig_data_format(cb_norm, cb_b);
            pack_reconfig_data_format(cb_out_xc);
            add_init(cb_norm, cb_b);
            cb_reserve_back(cb_out_xc, BATCH);
            for (uint32_t b = 0; b < BATCH; b += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) add_tiles(cb_norm, cb_b, b + i, c + b + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_out_xc);
                tile_regs_release();
            }
            cb_pop_front(cb_norm, BATCH);
            cb_push_back(cb_out_xc, BATCH);
        }
        cb_pop_front(cb_xc, W_t);
        cb_pop_front(cb_rstd, 1);
    }
    if (loaded_seg != 99) {
        cb_pop_front(cb_g, W_t);
        cb_pop_front(cb_w, W_t);
        cb_pop_front(cb_b, W_t);
    }
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
