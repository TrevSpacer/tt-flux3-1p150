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
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"

template <uint32_t HGRP, uint32_t HD_T>
FORCE_INLINE void process_head_group(
    uint32_t cb_in, uint32_t cb_w, uint32_t cb_cos, uint32_t cb_sin,
    uint32_t cb_tmat, uint32_t cb_sc, uint32_t cb_eps,
    uint32_t cb_sq, uint32_t cb_rstd, uint32_t cb_xn, uint32_t cb_xrot, uint32_t cb_tmp, uint32_t cb_out) {
    constexpr uint32_t TGRP = HGRP * HD_T;
    cb_wait_front(cb_in, TGRP);

    // 1. x^2 -> cb_tmp[0..TGRP-1] (NO llk_pack_reconfig_l1_acc!)
    reconfig_data_format(cb_in, cb_in);
    pack_reconfig_data_format(cb_tmp);
    mul_init(cb_in, cb_in);
    cb_reserve_back(cb_tmp, TGRP);
    for (uint32_t t = 0; t < TGRP; t += 4) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) mul_tiles(cb_in, cb_in, t + i, t + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_tmp);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, TGRP);
    cb_wait_front(cb_tmp, TGRP);

    // 2. Reduce 4 tiles per head -> cb_sq[0..HGRP-1]
    reconfig_data_format(cb_sc, cb_tmp);
    pack_reconfig_data_format(cb_sq);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_sc, cb_sq);
    cb_reserve_back(cb_sq, HGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c)
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_sc, hb + c, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    reduce_uninit();
    cb_pop_front(cb_tmp, TGRP);
    cb_push_back(cb_sq, HGRP);
    cb_wait_front(cb_sq, HGRP);

    // 3. +eps + rsqrt -> cb_rstd[0..HGRP-1]
    reconfig_data_format(cb_sq, cb_eps);
    pack_reconfig_data_format(cb_rstd);
    add_init(cb_sq, cb_eps);
    cb_reserve_back(cb_rstd, HGRP);
    for (uint32_t h = 0; h < HGRP; h += 4) {
        uint32_t n = (HGRP - h < 4) ? (HGRP - h) : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) add_tiles(cb_sq, cb_eps, h + i, 0, i);
        rsqrt_tile_init();
        for (uint32_t i = 0; i < n; ++i) rsqrt_tile(i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) pack_tile(i, cb_rstd);
        tile_regs_release();
    }
    cb_pop_front(cb_sq, HGRP);
    cb_push_back(cb_rstd, HGRP);
    cb_wait_front(cb_rstd, HGRP);

    // 4. x * rstd (col-bcast) -> cb_xn[0..TGRP-1]
    reconfig_data_format(cb_in, cb_rstd);
    pack_reconfig_data_format(cb_xn);
    mul_bcast_cols_init(cb_in, cb_rstd);
    cb_reserve_back(cb_xn, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles_bcast_cols(cb_in, cb_rstd, hb + c, h, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_xn);
        tile_regs_release();
    }
    cb_pop_front(cb_in, TGRP);
    cb_pop_front(cb_rstd, HGRP);
    cb_push_back(cb_xn, TGRP);
    cb_wait_front(cb_xn, TGRP);

    // 5. x_rms * w -> cb_xrot[0..TGRP-1]
    reconfig_data_format(cb_xn, cb_w);
    pack_reconfig_data_format(cb_xrot);
    mul_init(cb_xn, cb_w);
    cb_reserve_back(cb_xrot, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles(cb_xn, cb_w, hb + c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_xrot);
        tile_regs_release();
    }
    cb_pop_front(cb_xn, TGRP);
    cb_push_back(cb_xrot, TGRP);
    cb_wait_front(cb_xrot, TGRP);

    // 6. rot = normed @ trans_mat -> cb_xn[0..TGRP-1]
    reconfig_data_format(cb_tmat, cb_xrot);
    pack_reconfig_data_format(cb_xn);
    matmul_block_init(cb_xrot, cb_tmat, 0, 1, HD_T, 1);
    cb_reserve_back(cb_xn, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        tile_regs_acquire();
        matmul_block(cb_xrot, cb_tmat, h * HD_T, 0, 0, 0, 1, HD_T, 1);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_xn);
        tile_regs_release();
    }
    cb_push_back(cb_xn, TGRP);
    cb_wait_front(cb_xn, TGRP);

    // 7. normed * cos -> cb_tmp
    reconfig_data_format(cb_xrot, cb_cos);
    pack_reconfig_data_format(cb_tmp);
    mul_init(cb_xrot, cb_cos);
    cb_reserve_back(cb_tmp, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles(cb_xrot, cb_cos, hb + c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_tmp);
        tile_regs_release();
    }
    cb_pop_front(cb_xrot, TGRP);
    cb_push_back(cb_tmp, TGRP);
    cb_wait_front(cb_tmp, TGRP);

    // 8. rot * sin -> cb_xrot
    reconfig_data_format(cb_xn, cb_sin);
    pack_reconfig_data_format(cb_xrot);
    mul_init(cb_xn, cb_sin);
    cb_reserve_back(cb_xrot, TGRP);
    for (uint32_t h = 0; h < HGRP; ++h) {
        uint32_t hb = h * HD_T;
        tile_regs_acquire();
        for (uint32_t c = 0; c < HD_T; ++c) mul_tiles(cb_xn, cb_sin, hb + c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < HD_T; ++c) pack_tile(c, cb_xrot);
        tile_regs_release();
    }
    cb_pop_front(cb_xn, TGRP);
    cb_push_back(cb_xrot, TGRP);
    cb_wait_front(cb_xrot, TGRP);

    // 9. cb_tmp + cb_xrot -> cb_out
    reconfig_data_format(cb_tmp, cb_xrot);
    pack_reconfig_data_format(cb_out);
    add_init(cb_tmp, cb_xrot);
    cb_reserve_back(cb_out, TGRP);
    for (uint32_t t = 0; t < TGRP; t += 4) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; ++i) add_tiles(cb_tmp, cb_xrot, t + i, t + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_out);
        tile_regs_release();
    }
    cb_pop_front(cb_tmp, TGRP);
    cb_pop_front(cb_xrot, TGRP);
    cb_push_back(cb_out, TGRP);
}

void kernel_main() {
    constexpr uint32_t cb_q = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v = get_compile_time_arg_val(2);
    constexpr uint32_t cb_wq = get_compile_time_arg_val(3);
    constexpr uint32_t cb_wk = get_compile_time_arg_val(4);
    constexpr uint32_t cb_cos = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sin = get_compile_time_arg_val(6);
    constexpr uint32_t cb_tmat = get_compile_time_arg_val(7);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(8);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(9);
    constexpr uint32_t cb_sq = get_compile_time_arg_val(10);
    constexpr uint32_t cb_rstd = get_compile_time_arg_val(11);
    constexpr uint32_t cb_xn = get_compile_time_arg_val(12);
    constexpr uint32_t cb_xrot = get_compile_time_arg_val(13);
    constexpr uint32_t cb_tmp = get_compile_time_arg_val(14);
    constexpr uint32_t cb_oq = get_compile_time_arg_val(15);
    constexpr uint32_t cb_ok = get_compile_time_arg_val(16);
    constexpr uint32_t cb_ov = get_compile_time_arg_val(17);
    constexpr uint32_t NH = get_compile_time_arg_val(18);
    constexpr uint32_t HD_T = get_compile_time_arg_val(19);
    constexpr uint32_t HGRP = get_compile_time_arg_val(20);
    constexpr uint32_t TGRP = HGRP * HD_T;

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xrot, cb_tmat, cb_xn);
    matmul_init(cb_xrot, cb_tmat);
    compute_kernel_hw_startup(cb_q, cb_q, cb_tmp);

    cb_wait_front(cb_wq, HD_T);
    cb_wait_front(cb_wk, HD_T);
    cb_wait_front(cb_tmat, 1);
    cb_wait_front(cb_sc, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t r = r_start; r < r_end; ++r) {
        cb_wait_front(cb_cos, HD_T);
        cb_wait_front(cb_sin, HD_T);
        for (uint32_t hg = 0; hg < NH; hg += HGRP) {
            process_head_group<HGRP, HD_T>(cb_q, cb_wq, cb_cos, cb_sin, cb_tmat, cb_sc, cb_eps, cb_sq, cb_rstd, cb_xn, cb_xrot, cb_tmp, cb_oq);
            process_head_group<HGRP, HD_T>(cb_k, cb_wk, cb_cos, cb_sin, cb_tmat, cb_sc, cb_eps, cb_sq, cb_rstd, cb_xn, cb_xrot, cb_tmp, cb_ok);
            cb_wait_front(cb_v, TGRP);
            reconfig_data_format(cb_v, cb_v);
            pack_reconfig_data_format(cb_ov);
            copy_init(cb_v);
            cb_reserve_back(cb_ov, TGRP);
            for (uint32_t t = 0; t < TGRP; t += 4) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < 4; ++i) copy_tile(cb_v, t + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 4; ++i) pack_tile(i, cb_ov);
                tile_regs_release();
            }
            cb_pop_front(cb_v, TGRP);
            cb_push_back(cb_ov, TGRP);
        }
        cb_pop_front(cb_cos, HD_T);
        cb_pop_front(cb_sin, HD_T);
    }
    cb_pop_front(cb_wq, HD_T);
    cb_pop_front(cb_wk, HD_T);
    cb_pop_front(cb_tmat, 1);
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
