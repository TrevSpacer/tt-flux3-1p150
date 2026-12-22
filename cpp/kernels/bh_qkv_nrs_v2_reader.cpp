// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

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
    constexpr uint32_t NH = get_compile_time_arg_val(10);
    constexpr uint32_t HD_T = get_compile_time_arg_val(11);
    constexpr uint32_t HGRP = get_compile_time_arg_val(12);
    constexpr uint32_t W_T = NH * HD_T;
    constexpr uint32_t TGRP = HGRP * HD_T;
    constexpr auto q_args = TensorAccessorArgs<13>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto wq_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto wk_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<wk_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto tmat_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<tmat_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t tb_bf16 = get_tile_size(cb_q);
    const uint32_t tb_fp32 = get_tile_size(cb_cos);

    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0), tb_bf16);
    const auto k_acc = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1), tb_bf16);
    const auto v_acc = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2), tb_bf16);
    const auto wq_acc = TensorAccessor(wq_args, get_common_arg_val<uint32_t>(3), tb_bf16);
    const auto wk_acc = TensorAccessor(wk_args, get_common_arg_val<uint32_t>(4), tb_bf16);
    const auto cos_acc = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(5), tb_fp32);
    const auto sin_acc = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(6), tb_fp32);
    const auto tmat_acc = TensorAccessor(tmat_args, get_common_arg_val<uint32_t>(7), tb_bf16);
    const auto sc_acc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(8), tb_fp32);
    const auto eps_acc = TensorAccessor(eps_args, get_common_arg_val<uint32_t>(9), tb_fp32);

    cb_reserve_back(cb_wq, HD_T);
    cb_reserve_back(cb_wk, HD_T);
    cb_reserve_back(cb_tmat, 1);
    cb_reserve_back(cb_sc, 1);
    cb_reserve_back(cb_eps, 1);
    uint32_t lwq = get_write_ptr(cb_wq), lwk = get_write_ptr(cb_wk);
    for (uint32_t c = 0; c < HD_T; ++c) {
        noc_async_read_tile(c, wq_acc, lwq);
        noc_async_read_tile(c, wk_acc, lwk);
        lwq += tb_bf16; lwk += tb_bf16;
    }
    noc_async_read_tile(0, tmat_acc, get_write_ptr(cb_tmat));
    noc_async_read_tile(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_tile(0, eps_acc, get_write_ptr(cb_eps));
    noc_async_read_barrier();
    cb_push_back(cb_wq, HD_T);
    cb_push_back(cb_wk, HD_T);
    cb_push_back(cb_tmat, 1);
    cb_push_back(cb_sc, 1);
    cb_push_back(cb_eps, 1);

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t row_base = r * W_T;
        const uint32_t cs_base = r * HD_T;

        cb_reserve_back(cb_cos, HD_T);
        cb_reserve_back(cb_sin, HD_T);
        uint32_t lcos = get_write_ptr(cb_cos), lsin = get_write_ptr(cb_sin);
        for (uint32_t c = 0; c < HD_T; ++c) {
            noc_async_read_tile(cs_base + c, cos_acc, lcos);
            noc_async_read_tile(cs_base + c, sin_acc, lsin);
            lcos += tb_fp32; lsin += tb_fp32;
        }
        noc_async_read_barrier();
        cb_push_back(cb_cos, HD_T);
        cb_push_back(cb_sin, HD_T);

        // Interleave Q, K, V in 8-head (32-tile) groups so reader/compute/writer pipeline cleanly!
        for (uint32_t hg = 0; hg < NH; hg += HGRP) {
            const uint32_t gb = row_base + hg * HD_T;
            cb_reserve_back(cb_q, TGRP);
            uint32_t lq = get_write_ptr(cb_q);
            for (uint32_t i = 0; i < TGRP; ++i) {
                noc_async_read_tile(gb + i, q_acc, lq);
                lq += tb_bf16;
            }
            noc_async_read_barrier();
            cb_push_back(cb_q, TGRP);

            cb_reserve_back(cb_k, TGRP);
            uint32_t lk = get_write_ptr(cb_k);
            for (uint32_t i = 0; i < TGRP; ++i) {
                noc_async_read_tile(gb + i, k_acc, lk);
                lk += tb_bf16;
            }
            noc_async_read_barrier();
            cb_push_back(cb_k, TGRP);

            cb_reserve_back(cb_v, TGRP);
            uint32_t lv = get_write_ptr(cb_v);
            for (uint32_t i = 0; i < TGRP; ++i) {
                noc_async_read_tile(gb + i, v_acc, lv);
                lv += tb_bf16;
            }
            noc_async_read_barrier();
            cb_push_back(cb_v, TGRP);
        }
    }
}
