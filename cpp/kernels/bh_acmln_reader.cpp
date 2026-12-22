// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_g = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_x = get_compile_time_arg_val(3);
    constexpr uint32_t cb_p = get_compile_time_arg_val(4);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(5);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(6);
    constexpr uint32_t W_t = get_compile_time_arg_val(7);
    constexpr uint32_t r_img_end = get_compile_time_arg_val(8);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(9);
    constexpr uint32_t BATCH = get_compile_time_arg_val(10);
    constexpr auto x_args = TensorAccessorArgs<11>();
    constexpr auto p_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t eps_addr = get_common_arg_val<uint32_t>(6);

    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_sc = get_tile_size(cb_sc);
    const uint32_t tb_eps = get_tile_size(cb_eps);

    const auto x_acc = TensorAccessor(x_args, x_addr, tb_x);
    const auto p_acc = TensorAccessor(p_args, p_addr, tb_x);
    const auto g_acc = TensorAccessor(g_args, g_addr, tb_x);
    const auto w_acc = TensorAccessor(w_args, w_addr, tb_x);
    const auto b_acc = TensorAccessor(b_args, b_addr, tb_x);
    const auto sc_acc = TensorAccessor(sc_args, sc_addr, tb_sc);
    const auto eps_acc = TensorAccessor(eps_args, eps_addr, tb_eps);

    cb_reserve_back(cb_sc, 1);
    cb_reserve_back(cb_eps, 1);
    noc_async_read_tile(0, sc_acc, get_write_ptr(cb_sc));
    noc_async_read_tile(0, eps_acc, get_write_ptr(cb_eps));
    noc_async_read_barrier();
    cb_push_back(cb_sc, 1);
    cb_push_back(cb_eps, 1);

    uint32_t loaded_seg = 99;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t seg = (r < r_img_end) ? 0 : ((r < r_ref_end) ? 1 : 2);
        if (seg != loaded_seg) {
            cb_reserve_back(cb_g, W_t);
            cb_reserve_back(cb_w, W_t);
            cb_reserve_back(cb_b, W_t);
            uint32_t lg = get_write_ptr(cb_g);
            uint32_t lw = get_write_ptr(cb_w);
            uint32_t lb = get_write_ptr(cb_b);
            uint32_t base = seg * W_t;
            for (uint32_t c = 0; c < W_t; ++c) {
                noc_async_read_tile(base + c, g_acc, lg);
                noc_async_read_tile(base + c, w_acc, lw);
                noc_async_read_tile(base + c, b_acc, lb);
                lg += tb_x;
                lw += tb_x;
                lb += tb_x;
            }
            noc_async_read_barrier();
            cb_push_back(cb_g, W_t);
            cb_push_back(cb_w, W_t);
            cb_push_back(cb_b, W_t);
            loaded_seg = seg;
        }
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            cb_reserve_back(cb_x, BATCH);
            cb_reserve_back(cb_p, BATCH);
            uint32_t lx = get_write_ptr(cb_x);
            uint32_t lp = get_write_ptr(cb_p);
            for (uint32_t i = 0; i < BATCH; ++i) {
                uint32_t tidx = row_base + c + i;
                noc_async_read_tile(tidx, x_acc, lx);
                noc_async_read_tile(tidx, p_acc, lp);
                lx += tb_x;
                lp += tb_x;
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, BATCH);
            cb_push_back(cb_p, BATCH);
        }
    }
}
