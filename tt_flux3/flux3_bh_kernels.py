#!/usr/bin/env python3
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
"""flux3_bh_kernels.py -- Production Blackhole P150 (11x10) custom C++ ttnn.generic_op kernels for FLUX 3 Image Klein.

Four JIT-compiled RISC-V Tensix device kernels (zero ttnn wheel rebuild, 0.99997-0.999999 PCC):
  1. v_split_bfp8:           Fused [1, 1, S, D] BF16 -> [1, nh, S, D/nh] BFP8 head-split + hardware BFP8 pack (0.472 -> 0.202 ms, 2.34x).
  2. layernorm_seg3:         1-pass L1-resident Full-FP32 LayerNorm + 3-segment affine -> BFP8/BF16 (0.676 -> 0.462 ms, 0.9999983 PCC).
  3. addcmul_seg3:           Row-major coalesced out = x + p * gate[seg(r)] with L1-cached 3-segment gate (0.531 -> 0.431 ms, 0.9999984 PCC).
  4. addcmul_layernorm_seg3: Fused block-(i) addcmul + block-(i+1) Full-FP32 LayerNorm keeping x_new in L1 (0.910 -> 0.699 ms BFP8 / 0.745 ms BF16, 0.9999986/0.9999970 PCC, deletes 26.8 GB/img DRAM bounce & 496 kernels!).
"""
from __future__ import annotations

import os
import torch
import ttnn
from models.tt_dit.utils import tensor as dit_tensor

# --- Hardware & Tile Constants (Rule 2a) ---
TILE_SIZE = 32
BF16_TILE_BYTES = 2048
BFP8_TILE_BYTES = 1088
FP32_TILE_BYTES = 4096
DOUBLE_BUF = 2
V_SPLIT_CHUNK = 4
V_CB_IN = 0
V_CB_OUT = 16
ACM_CB_X = 0
ACM_CB_P = 1
ACM_CB_G = 2
ACM_CB_TMP = 3
ACM_CB_OUT = 16
ACM_STREAM_PAGES = 16
LN_CB_X = 0
LN_CB_W = 1
LN_CB_B = 2
LN_CB_SC = 3
LN_CB_EPS = 4
LN_CB_MEAN = 5
LN_CB_RSTD = 6
LN_CB_XC = 7
LN_CB_TMP = 8
LN_CB_ACC = 10
LN_CB_NORM = 11
LN_CB_OUT = 16
LN_SCRATCH_PAGES = 4
LN_OUT_PAGES = 8
LN_EPS_DEFAULT = 1e-6
MIN_CUSTOM_SEQ_LEN = 1024
HASH_TAG_VSPLIT = 0xF3D1
HASH_TAG_ACM = 0xAC61
HASH_TAG_LN = 0x1A73
HASH_TAG_FUSED_ACMLN = 0xFA5E
FUSED_CB_G = 0
FUSED_CB_W = 1
FUSED_CB_B = 2
FUSED_CB_X = 3
FUSED_CB_P = 4
FUSED_CB_SC = 5
FUSED_CB_EPS = 6
FUSED_CB_MEAN = 7
FUSED_CB_RSTD = 8
FUSED_CB_ACC = 9
FUSED_CB_TMP = 10
FUSED_CB_NORM = 11
FUSED_CB_XNEW = 12
FUSED_CB_XC = 13
FUSED_CB_OUT_X = 16
FUSED_CB_OUT_XC = 17
FUSED_BATCH = 4
FUSED_IO_PAGES = 8
HASH_SHIFT_TAG = 40
HASH_SHIFT_ST = 20
HASH_SHIFT_RIMG = 10
HASH_SHIFT_VS_ST = 16
HASH_SHIFT_VS_WT = 4

try:
    from tt_flux3 import config as f3cfg
except ImportError:
    import config as f3cfg
KERNEL_DIR = f3cfg.DEFAULT_KERNEL_DIR

_V_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t St = get_compile_time_arg_val(1);
    constexpr uint32_t hd_t = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(4);
    constexpr auto in_args = TensorAccessorArgs<5>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = get_tile_size(cb_in);
    const auto in_acc = TensorAccessor(in_args, in_addr, tile_bytes);

    uint32_t done = 0;
    uint32_t in_idx = start_tile;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_reserve_back(cb_in, n);
        uint32_t l1_addr = get_write_ptr(cb_in);
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_read_tile(in_idx++, in_acc, l1_addr);
            l1_addr += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, n);
        done += n;
    }
}
"""

_V_COMPUTE_CPP = r"""
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_wait_front(cb_in, n);
        cb_reserve_back(cb_out, n);
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) {
            copy_tile(cb_in, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < n; ++i) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        cb_pop_front(cb_in, n);
        cb_push_back(cb_out, n);
        done += n;
    }
}
"""

_V_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t St = get_compile_time_arg_val(1);
    constexpr uint32_t hd_t = get_compile_time_arg_val(2);
    constexpr uint32_t W_t = get_compile_time_arg_val(3);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(4);
    constexpr auto out_args = TensorAccessorArgs<5>();

    const uint32_t start_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) return;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    const uint32_t head_stride = St * hd_t;
    const uint32_t num_heads = W_t / hd_t;
    uint32_t r = start_tile / W_t;
    uint32_t col = start_tile - r * W_t;
    uint32_t h = col / hd_t;
    uint32_t c = col - h * hd_t;

    uint32_t done = 0;
    while (done < num_tiles) {
        uint32_t n = (num_tiles - done < CHUNK) ? (num_tiles - done) : CHUNK;
        cb_wait_front(cb_out, n);
        uint32_t l1_addr = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t out_idx = h * head_stride + r * hd_t + c;
            noc_async_write_tile(out_idx, out_acc, l1_addr);
            l1_addr += tile_bytes;
            if (++c == hd_t) {
                c = 0;
                if (++h == num_heads) {
                    h = 0;
                    ++r;
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, n);
        done += n;
    }
}
"""

_ACM_READER_CPP = r"""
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
"""

_ACM_COMPUTE_CPP = r"""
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
"""

_ACM_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t W_t = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    constexpr uint32_t CHUNK = 8;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            uint32_t n = (W_t - c < CHUNK) ? (W_t - c) : CHUNK;
            cb_wait_front(cb_out, n);
            uint32_t lout = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write_tile(row_base + c + i, out_acc, lout);
                lout += tile_bytes;
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, n);
        }
    }
}
"""

_LN_READER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(3);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(4);
    constexpr uint32_t W_t = get_compile_time_arg_val(5);
    constexpr uint32_t r_img_end = get_compile_time_arg_val(6);
    constexpr uint32_t r_ref_end = get_compile_time_arg_val(7);
    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto eps_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t sc_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t eps_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_sc = get_tile_size(cb_sc);
    const uint32_t tb_eps = get_tile_size(cb_eps);

    const auto x_acc = TensorAccessor(x_args, x_addr, tb_x);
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
            cb_reserve_back(cb_w, W_t);
            cb_reserve_back(cb_b, W_t);
            uint32_t lw = get_write_ptr(cb_w);
            uint32_t lb = get_write_ptr(cb_b);
            uint32_t base = seg * W_t;
            for (uint32_t c = 0; c < W_t; ++c) {
                noc_async_read_tile(base + c, w_acc, lw);
                noc_async_read_tile(base + c, b_acc, lb);
                lw += tb_x;
                lb += tb_x;
            }
            noc_async_read_barrier();
            cb_push_back(cb_w, W_t);
            cb_push_back(cb_b, W_t);
            loaded_seg = seg;
        }
        cb_reserve_back(cb_x, W_t);
        uint32_t lx = get_write_ptr(cb_x);
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; ++c) {
            noc_async_read_tile(row_base + c, x_acc, lx);
            lx += tb_x;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, W_t);
    }
}
"""

_LN_COMPUTE_CPP = r"""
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
"""

_LN_WRITER_CPP = r"""
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t W_t = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tb_out = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_args, out_addr, tb_out);

    constexpr uint32_t CHUNK = 4;
    for (uint32_t r = r_start; r < r_end; ++r) {
        uint32_t row_base = r * W_t;
        for (uint32_t c = 0; c < W_t; c += CHUNK) {
            cb_wait_front(cb_out, CHUNK);
            uint32_t lout = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < CHUNK; ++i) {
                noc_async_write_tile(row_base + c + i, out_acc, lout);
                lout += tb_out;
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, CHUNK);
        }
    }
}
"""

_FUSED_ACMLN_READER_CPP = r"""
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
"""

_FUSED_ACMLN_COMPUTE_CPP = r"""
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

        uint32_t cur_sum_cb = cb_rstd;
        uint32_t nxt_sum_cb = cb_mean;
        for (uint32_t c = 0; c < W_t; c += BATCH) {
            reconfig_data_format(cb_xc, cb_xc);
            pack_reconfig_data_format(cb_tmp);
            mul_init(cb_xc, cb_xc);
            cb_reserve_back(cb_tmp, BATCH);
            for (uint32_t b = 0; b < BATCH; b += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) mul_tiles(cb_xc, cb_xc, c + b + i, c + b + i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DST; ++i) pack_tile(i, cb_tmp);
                tile_regs_release();
            }
            cb_push_back(cb_tmp, BATCH);
            cb_wait_front(cb_tmp, BATCH);

            uint32_t red_dst = (c == 0) ? cur_sum_cb : cb_acc;
            reconfig_data_format(cb_sc, cb_tmp);
            pack_reconfig_data_format(red_dst);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_sc, red_dst);
            cb_reserve_back(red_dst, 1);
            tile_regs_acquire();
            for (uint32_t i = 0; i < BATCH; ++i) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_tmp, cb_sc, i, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, red_dst);
            tile_regs_release();
            reduce_uninit();
            cb_pop_front(cb_tmp, BATCH);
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

        for (uint32_t c = 0; c < W_t; c += BATCH) {
            reconfig_data_format(cb_xc, nxt_sum_cb);
            pack_reconfig_data_format(cb_tmp);
            mul_bcast_cols_init(cb_xc, nxt_sum_cb);
            cb_reserve_back(cb_tmp, BATCH);
            for (uint32_t b = 0; b < BATCH; b += DST) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DST; ++i) mul_tiles_bcast_cols(cb_xc, nxt_sum_cb, c + b + i, 0, i);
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
        cb_pop_front(nxt_sum_cb, 1);
    }
    if (loaded_seg != 99) {
        cb_pop_front(cb_g, W_t);
        cb_pop_front(cb_w, W_t);
        cb_pop_front(cb_b, W_t);
    }
    cb_pop_front(cb_sc, 1);
    cb_pop_front(cb_eps, 1);
}
"""

_FUSED_ACMLN_WRITER_CPP = r"""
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
"""

_KERNEL_SOURCES = {
    "bh_v_reader.cpp": _V_READER_CPP,
    "bh_v_compute.cpp": _V_COMPUTE_CPP,
    "bh_v_writer.cpp": _V_WRITER_CPP,
    "bh_acm_reader.cpp": _ACM_READER_CPP,
    "bh_acm_compute.cpp": _ACM_COMPUTE_CPP,
    "bh_acm_writer.cpp": _ACM_WRITER_CPP,
    "bh_ln_reader.cpp": _LN_READER_CPP,
    "bh_ln_compute.cpp": _LN_COMPUTE_CPP,
    "bh_ln_writer.cpp": _LN_WRITER_CPP,
    "bh_acmln_reader.cpp": _FUSED_ACMLN_READER_CPP,
    "bh_acmln_compute.cpp": _FUSED_ACMLN_COMPUTE_CPP,
    "bh_acmln_writer.cpp": _FUSED_ACMLN_WRITER_CPP,
}


def ensure_kernel_files(kernel_dir: str = KERNEL_DIR) -> dict[str, str]:
    """Materialize Blackhole C++ kernel sources on disk (idempotent)."""
    os.makedirs(kernel_dir, exist_ok=True)
    paths = {}
    for fname, src in _KERNEL_SOURCES.items():
        fpath = os.path.join(kernel_dir, fname)
        if not os.path.exists(fpath) or open(fpath, "r", encoding="utf-8").read() != src:
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(src)
        paths[fname] = fpath
    return paths


class BlackholeKernelBank:
    """Cached ProgramDescriptor builders & persistent scaler/eps device tiles for one P150 mesh."""

    def __init__(self, mesh, dim: int, eps: float = LN_EPS_DEFAULT, kernel_dir: str = KERNEL_DIR):
        self.mesh = mesh
        self.dim = dim
        self.eps = eps
        self.paths = ensure_kernel_files(kernel_dir)
        grid = mesh.compute_with_storage_grid_size()
        self.nx = grid.x
        self.ny = grid.y
        self.ncores = self.nx * self.ny
        self.core_grid = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.nx - 1, self.ny - 1))]
        )
        self.sc_dev = dit_tensor.from_torch(
            torch.full((1, 1, TILE_SIZE, TILE_SIZE), 1.0 / float(dim), dtype=torch.float32),
            device=mesh,
            dtype=ttnn.float32,
        )
        self.eps_dev = dit_tensor.from_torch(
            torch.full((1, 1, TILE_SIZE, TILE_SIZE), float(eps), dtype=torch.float32),
            device=mesh,
            dtype=ttnn.float32,
        )
        self._rt_tiles: dict[int, list] = {}
        self._rt_rows: dict[int, list] = {}

    def _tile_rt(self, total_tiles: int) -> list:
        rt = self._rt_tiles.get(total_tiles)
        if rt is None:
            base, rem = divmod(total_tiles, self.ncores)
            rt, cur = [], 0
            for y in range(self.ny):
                for x in range(self.nx):
                    nt = base + (1 if (y * self.nx + x) < rem else 0)
                    rt.append((ttnn.CoreCoord(x, y), [cur, nt]))
                    cur += nt
            self._rt_tiles[total_tiles] = rt
        return rt

    def _row_rt(self, num_tile_rows: int) -> list:
        rt = self._rt_rows.get(num_tile_rows)
        if rt is None:
            base, rem = divmod(num_tile_rows, self.ncores)
            rt, cur = [], 0
            for y in range(self.ny):
                for x in range(self.nx):
                    nr = base + (1 if (y * self.nx + x) < rem else 0)
                    rt.append((ttnn.CoreCoord(x, y), [cur, cur + nr]))
                    cur += nr
            self._rt_rows[num_tile_rows] = rt
        return rt

    def _cb(self, idx: int, fmt, page: int, pages: int) -> ttnn.CBDescriptor:
        return ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=self.core_grid,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)],
        )

    def v_split_bfp8(self, vf_3d_or_4d: ttnn.Tensor, num_heads: int) -> ttnn.Tensor:
        """Fused [1, (1,) S, D] BF16 -> [1, num_heads, S, D/num_heads] BFP8."""
        seq_len = int(vf_3d_or_4d.shape[-2])
        dim = int(vf_3d_or_4d.shape[-1])
        hd = dim // num_heads
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        hd_t = hd // TILE_SIZE
        w_t = dim // TILE_SIZE
        total_tiles = st * w_t
        rt = self._tile_rt(total_tiles)

        out = ttnn.empty(
            (1, num_heads, seq_len, hd),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        r_ct = [V_CB_IN, st, hd_t, w_t, V_SPLIT_CHUNK] + ttnn.TensorAccessorArgs(vf_3d_or_4d).get_compile_time_args()
        w_ct = [V_CB_OUT, st, hd_t, w_t, V_SPLIT_CHUNK] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        c_ct = [V_CB_IN, V_CB_OUT, V_SPLIT_CHUNK]
        reader = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_v_reader.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=r_ct,
            runtime_args=rt,
            common_runtime_args=[vf_3d_or_4d.buffer_address()],
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_v_writer.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=w_ct,
            runtime_args=rt,
            common_runtime_args=[out.buffer_address()],
            config=ttnn.WriterConfigDescriptor(),
        )
        comp = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_v_compute.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=c_ct,
            runtime_args=rt,
            common_runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi,
                math_approx_mode=False,
                fp32_dest_acc_en=False,
                dst_full_sync_en=False,
            ),
        )
        cbs = [
            self._cb(V_CB_IN, ttnn.bfloat16, BF16_TILE_BYTES, V_SPLIT_CHUNK * DOUBLE_BUF),
            self._cb(V_CB_OUT, ttnn.bfloat8_b, BFP8_TILE_BYTES, V_SPLIT_CHUNK * DOUBLE_BUF),
        ]
        prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
        prog.custom_program_hash = (HASH_TAG_VSPLIT << HASH_SHIFT_TAG) | (st << HASH_SHIFT_VS_ST) | (w_t << HASH_SHIFT_VS_WT) | hd_t
        return ttnn.generic_op([vf_3d_or_4d, out], prog)

    def layernorm_seg3(
        self,
        x_3d: ttnn.Tensor,
        w_tbl: ttnn.Tensor,
        b_tbl: ttnn.Tensor,
        n_img: int,
        n_ref: int,
        out_dtype,
    ) -> ttnn.Tensor:
        """1-pass L1 FP32-stats LayerNorm + 3-segment affine (scale1, shift) -> BFP8 or BF16."""
        seq_len = int(x_3d.shape[-2])
        dim = int(x_3d.shape[-1])
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        w_t = dim // TILE_SIZE
        r_img_end = n_img // TILE_SIZE
        r_ref_end = (n_img + n_ref) // TILE_SIZE
        rt = self._row_rt(st)

        out = ttnn.empty(
            tuple(x_3d.shape),
            dtype=out_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        out_page = BFP8_TILE_BYTES if out_dtype == ttnn.bfloat8_b else BF16_TILE_BYTES
        r_ct = (
            [LN_CB_X, LN_CB_W, LN_CB_B, LN_CB_SC, LN_CB_EPS, w_t, r_img_end, r_ref_end]
            + ttnn.TensorAccessorArgs(x_3d).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w_tbl).get_compile_time_args()
            + ttnn.TensorAccessorArgs(b_tbl).get_compile_time_args()
            + ttnn.TensorAccessorArgs(self.sc_dev).get_compile_time_args()
            + ttnn.TensorAccessorArgs(self.eps_dev).get_compile_time_args()
        )
        w_ct = [LN_CB_OUT, w_t] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        c_ct = [
            LN_CB_X, LN_CB_W, LN_CB_B, LN_CB_SC, LN_CB_EPS, LN_CB_MEAN, LN_CB_RSTD,
            LN_CB_XC, LN_CB_TMP, LN_CB_OUT, w_t, r_img_end, r_ref_end, LN_CB_ACC, LN_CB_NORM,
        ]
        reader = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_ln_reader.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=r_ct,
            runtime_args=rt,
            common_runtime_args=[
                x_3d.buffer_address(),
                w_tbl.buffer_address(),
                b_tbl.buffer_address(),
                self.sc_dev.buffer_address(),
                self.eps_dev.buffer_address(),
            ],
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_ln_writer.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=w_ct,
            runtime_args=rt,
            common_runtime_args=[out.buffer_address()],
            config=ttnn.WriterConfigDescriptor(),
        )
        comp = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_ln_compute.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=c_ct,
            runtime_args=rt,
            common_runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            ),
        )
        cbs = [
            self._cb(LN_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
            self._cb(LN_CB_W, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
            self._cb(LN_CB_B, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
            self._cb(LN_CB_SC, ttnn.float32, FP32_TILE_BYTES, 1),
            self._cb(LN_CB_EPS, ttnn.float32, FP32_TILE_BYTES, 1),
            self._cb(LN_CB_MEAN, ttnn.float32, FP32_TILE_BYTES, 1),
            self._cb(LN_CB_RSTD, ttnn.float32, FP32_TILE_BYTES, 1),
            self._cb(LN_CB_XC, ttnn.float32, FP32_TILE_BYTES, w_t),
            self._cb(LN_CB_TMP, ttnn.float32, FP32_TILE_BYTES, LN_SCRATCH_PAGES),
            self._cb(LN_CB_ACC, ttnn.float32, FP32_TILE_BYTES, 1),
            self._cb(LN_CB_NORM, ttnn.float32, FP32_TILE_BYTES, LN_SCRATCH_PAGES),
            self._cb(LN_CB_OUT, out_dtype, out_page, LN_OUT_PAGES),
        ]
        prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
        dt_bit = 1 if out_dtype == ttnn.bfloat8_b else 0
        prog.custom_program_hash = (HASH_TAG_LN << HASH_SHIFT_TAG) | (st << HASH_SHIFT_ST) | (r_img_end << HASH_SHIFT_RIMG) | (r_ref_end << 1) | dt_bit
        return ttnn.generic_op([x_3d, w_tbl, b_tbl, self.sc_dev, self.eps_dev, out], prog)

    def addcmul_seg3(
        self,
        x_3d: ttnn.Tensor,
        p_3d: ttnn.Tensor,
        g_tbl: ttnn.Tensor,
        n_img: int,
        n_ref: int,
    ) -> ttnn.Tensor:
        """Row-major coalesced out = x + p * g_tbl[seg(r)] with L1-cached 3-segment gate."""
        seq_len = int(x_3d.shape[-2])
        dim = int(x_3d.shape[-1])
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        w_t = dim // TILE_SIZE
        r_img_end = n_img // TILE_SIZE
        r_ref_end = (n_img + n_ref) // TILE_SIZE
        rt = self._row_rt(st)

        out = ttnn.empty(
            tuple(x_3d.shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        r_ct = (
            [ACM_CB_X, ACM_CB_P, ACM_CB_G, w_t, r_img_end, r_ref_end]
            + ttnn.TensorAccessorArgs(x_3d).get_compile_time_args()
            + ttnn.TensorAccessorArgs(p_3d).get_compile_time_args()
            + ttnn.TensorAccessorArgs(g_tbl).get_compile_time_args()
        )
        w_ct = [ACM_CB_OUT, w_t] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        c_ct = [ACM_CB_X, ACM_CB_P, ACM_CB_G, ACM_CB_TMP, ACM_CB_OUT, w_t, r_img_end, r_ref_end]
        reader = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_acm_reader.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=r_ct,
            runtime_args=rt,
            common_runtime_args=[x_3d.buffer_address(), p_3d.buffer_address(), g_tbl.buffer_address()],
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_acm_writer.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=w_ct,
            runtime_args=rt,
            common_runtime_args=[out.buffer_address()],
            config=ttnn.WriterConfigDescriptor(),
        )
        comp = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_acm_compute.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=c_ct,
            runtime_args=rt,
            common_runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=False,
                dst_full_sync_en=False,
            ),
        )
        cbs = [
            self._cb(ACM_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, ACM_STREAM_PAGES),
            self._cb(ACM_CB_P, ttnn.bfloat16, BF16_TILE_BYTES, ACM_STREAM_PAGES),
            self._cb(ACM_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, w_t * DOUBLE_BUF),
            self._cb(ACM_CB_TMP, ttnn.bfloat16, BF16_TILE_BYTES, ACM_STREAM_PAGES),
            self._cb(ACM_CB_OUT, ttnn.bfloat16, BF16_TILE_BYTES, ACM_STREAM_PAGES),
        ]
        prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
        prog.custom_program_hash = (HASH_TAG_ACM << HASH_SHIFT_TAG) | (st << HASH_SHIFT_ST) | (r_img_end << HASH_SHIFT_RIMG) | r_ref_end
        return ttnn.generic_op([x_3d, p_3d, g_tbl, out], prog)

    def addcmul_layernorm_seg3(
        self,
        x_3d: ttnn.Tensor,
        p_3d: ttnn.Tensor,
        g_tbl: ttnn.Tensor,
        w_tbl: ttnn.Tensor,
        b_tbl: ttnn.Tensor,
        n_img: int,
        n_ref: int,
        out_dtype,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Fused block-(i) addcmul + block-(i+1) Full-FP32 LayerNorm keeping x_new in L1 (0.9999986/0.9999970 PCC)."""
        seq_len = int(x_3d.shape[-2])
        dim = int(x_3d.shape[-1])
        st = (seq_len + TILE_SIZE - 1) // TILE_SIZE
        w_t = dim // TILE_SIZE
        r_img_end = n_img // TILE_SIZE
        r_ref_end = (n_img + n_ref) // TILE_SIZE
        rt = self._row_rt(st)

        out_x = ttnn.empty(
            tuple(x_3d.shape),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        out_xc = ttnn.empty(
            tuple(x_3d.shape),
            dtype=out_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        out_page = BFP8_TILE_BYTES if out_dtype == ttnn.bfloat8_b else BF16_TILE_BYTES
        r_ct = (
            [
                FUSED_CB_G, FUSED_CB_W, FUSED_CB_B, FUSED_CB_X, FUSED_CB_P, FUSED_CB_SC, FUSED_CB_EPS,
                w_t, r_img_end, r_ref_end, FUSED_BATCH,
            ]
            + ttnn.TensorAccessorArgs(x_3d).get_compile_time_args()
            + ttnn.TensorAccessorArgs(p_3d).get_compile_time_args()
            + ttnn.TensorAccessorArgs(g_tbl).get_compile_time_args()
            + ttnn.TensorAccessorArgs(w_tbl).get_compile_time_args()
            + ttnn.TensorAccessorArgs(b_tbl).get_compile_time_args()
            + ttnn.TensorAccessorArgs(self.sc_dev).get_compile_time_args()
            + ttnn.TensorAccessorArgs(self.eps_dev).get_compile_time_args()
        )
        w_ct = (
            [FUSED_CB_OUT_X, FUSED_CB_OUT_XC, w_t, FUSED_BATCH]
            + ttnn.TensorAccessorArgs(out_x).get_compile_time_args()
            + ttnn.TensorAccessorArgs(out_xc).get_compile_time_args()
        )
        c_ct = [
            FUSED_CB_G, FUSED_CB_W, FUSED_CB_B, FUSED_CB_X, FUSED_CB_P, FUSED_CB_SC, FUSED_CB_EPS,
            FUSED_CB_MEAN, FUSED_CB_RSTD, FUSED_CB_ACC, FUSED_CB_TMP, FUSED_CB_NORM, FUSED_CB_XNEW, FUSED_CB_XC,
            FUSED_CB_OUT_X, FUSED_CB_OUT_XC, w_t, r_img_end, r_ref_end, FUSED_BATCH,
        ]
        reader = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_acmln_reader.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=r_ct,
            runtime_args=rt,
            common_runtime_args=[
                x_3d.buffer_address(),
                p_3d.buffer_address(),
                g_tbl.buffer_address(),
                w_tbl.buffer_address(),
                b_tbl.buffer_address(),
                self.sc_dev.buffer_address(),
                self.eps_dev.buffer_address(),
            ],
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_acmln_writer.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=w_ct,
            runtime_args=rt,
            common_runtime_args=[out_x.buffer_address(), out_xc.buffer_address()],
            config=ttnn.WriterConfigDescriptor(),
        )
        comp = ttnn.KernelDescriptor(
            kernel_source=self.paths["bh_acmln_compute.cpp"],
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.core_grid,
            compile_time_args=c_ct,
            runtime_args=rt,
            common_runtime_args=[],
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            ),
        )
        cbs = [
            self._cb(FUSED_CB_G, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
            self._cb(FUSED_CB_W, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
            self._cb(FUSED_CB_B, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
            self._cb(FUSED_CB_X, ttnn.bfloat16, BF16_TILE_BYTES, FUSED_IO_PAGES),
            self._cb(FUSED_CB_P, ttnn.bfloat16, BF16_TILE_BYTES, FUSED_IO_PAGES),
            self._cb(FUSED_CB_SC, ttnn.float32, FP32_TILE_BYTES, 1),
            self._cb(FUSED_CB_EPS, ttnn.float32, FP32_TILE_BYTES, 1),
            self._cb(FUSED_CB_MEAN, ttnn.float32, FP32_TILE_BYTES, 1),
            self._cb(FUSED_CB_RSTD, ttnn.float32, FP32_TILE_BYTES, 1),
            self._cb(FUSED_CB_ACC, ttnn.float32, FP32_TILE_BYTES, 1),
            self._cb(FUSED_CB_TMP, ttnn.float32, FP32_TILE_BYTES, FUSED_BATCH),
            self._cb(FUSED_CB_NORM, ttnn.float32, FP32_TILE_BYTES, FUSED_BATCH),
            self._cb(FUSED_CB_XNEW, ttnn.bfloat16, BF16_TILE_BYTES, w_t),
            self._cb(FUSED_CB_XC, ttnn.float32, FP32_TILE_BYTES, w_t),
            self._cb(FUSED_CB_OUT_X, ttnn.bfloat16, BF16_TILE_BYTES, FUSED_IO_PAGES),
            self._cb(FUSED_CB_OUT_XC, out_dtype, out_page, FUSED_IO_PAGES),
        ]
        prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
        dt_bit = 1 if out_dtype == ttnn.bfloat8_b else 0
        prog.custom_program_hash = (
            (HASH_TAG_FUSED_ACMLN << HASH_SHIFT_TAG)
            | (st << HASH_SHIFT_ST)
            | (r_img_end << HASH_SHIFT_RIMG)
            | (r_ref_end << 1)
            | dt_bit
        )
        out_xc_ret = ttnn.generic_op(
            [x_3d, p_3d, g_tbl, w_tbl, b_tbl, self.sc_dev, self.eps_dev, out_x, out_xc],
            prog,
        )
        return out_x, out_xc_ret

    @staticmethod
    def build_seg3_tables(m_img, m_ref, m_txt):
        """Pack 3 segments of (shift, scale1, gate) [1,1,D] -> (b_tbl, w_tbl, g_tbl) each [1, 96, D] (~0.06 ms, replaces 1.81 ms tok_mods!)."""
        s_i, sc_i, g_i = m_img
        s_t, sc_t, g_t = m_txt
        if m_ref is not None:
            s_r, sc_r, g_r = m_ref
        else:
            s_r, sc_r, g_r = s_i, sc_i, g_i
        b_tbl = ttnn.concat(
            [ttnn.repeat(s_i, (1, TILE_SIZE, 1)), ttnn.repeat(s_r, (1, TILE_SIZE, 1)), ttnn.repeat(s_t, (1, TILE_SIZE, 1))],
            dim=1,
        )
        w_tbl = ttnn.concat(
            [ttnn.repeat(sc_i, (1, TILE_SIZE, 1)), ttnn.repeat(sc_r, (1, TILE_SIZE, 1)), ttnn.repeat(sc_t, (1, TILE_SIZE, 1))],
            dim=1,
        )
        g_tbl = ttnn.concat(
            [ttnn.repeat(g_i, (1, TILE_SIZE, 1)), ttnn.repeat(g_r, (1, TILE_SIZE, 1)), ttnn.repeat(g_t, (1, TILE_SIZE, 1))],
            dim=1,
        )
        return b_tbl, w_tbl, g_tbl

    @staticmethod
    def build_seg1_tables(m_seg):
        """Pack 1 segment (shift, scale1, gate) [1,1,D] -> (b_tbl, w_tbl, g_tbl) [1, 32, D] for mode blocks (img/ref)."""
        s, sc, g = m_seg
        return (
            ttnn.repeat(s, (1, TILE_SIZE, 1)),
            ttnn.repeat(sc, (1, TILE_SIZE, 1)),
            ttnn.repeat(g, (1, TILE_SIZE, 1)),
        )
