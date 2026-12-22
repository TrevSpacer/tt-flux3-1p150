// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void zero_tile_f32(uint32_t* tile_ptr) {
    for (uint32_t i = 0; i < 1024; i += 4) {
        tile_ptr[i]     = 0u;
        tile_ptr[i + 1] = 0u;
        tile_ptr[i + 2] = 0u;
        tile_ptr[i + 3] = 0u;
    }
}

FORCE_INLINE void write_row0_only_f32(uint32_t* tile_ptr, const uint32_t* vec32) {
    for (uint32_t i = 0; i < 16; ++i) tile_ptr[i] = vec32[i];
    for (uint32_t i = 0; i < 16; ++i) tile_ptr[256 + i] = vec32[16 + i];
}

FORCE_INLINE void extract_row0_bf16_tile_to_f32(const uint16_t* bf16_tile, uint32_t* dst32) {
    for (uint32_t i = 0; i < 16; ++i) dst32[i] = uint32_t(bf16_tile[i]) << 16;
    for (uint32_t i = 0; i < 16; ++i) dst32[16 + i] = uint32_t(bf16_tile[256 + i]) << 16;
}

FORCE_INLINE void fill_const_tile_f32(uint32_t cb_id, uint32_t bits) {
    cb_reserve_back(cb_id, 1);
    uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_id));
    for (uint32_t i = 0; i < 1024; i += 4) {
        p[i]     = bits;
        p[i + 1] = bits;
        p[i + 2] = bits;
        p[i + 3] = bits;
    }
    cb_push_back(cb_id, 1);
}

void kernel_main() {
    const uint32_t allp_addr    = get_arg_val<uint32_t>(0);
    const uint32_t hist_addr    = get_arg_val<uint32_t>(1);
    const uint32_t convw_addr   = get_arg_val<uint32_t>(2);
    const uint32_t params_addr  = get_arg_val<uint32_t>(3);
    const uint32_t S_addr       = get_arg_val<uint32_t>(4);
    const uint32_t h            = get_arg_val<uint32_t>(5);
    const uint32_t kh           = h >> 1;

    constexpr auto allp_args   = TensorAccessorArgs<0>();
    constexpr auto hist_args   = TensorAccessorArgs<allp_args.next_compile_time_args_offset()>();
    constexpr auto convw_args  = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    constexpr auto params_args = TensorAccessorArgs<convw_args.next_compile_time_args_offset()>();
    constexpr auto S_args      = TensorAccessorArgs<params_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_in_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_in_w      = tt::CBIndex::c_1;
    constexpr uint32_t cb_z         = tt::CBIndex::c_2;
    constexpr uint32_t cb_norm_w    = tt::CBIndex::c_3;
    constexpr uint32_t cb_scalars   = tt::CBIndex::c_4;
    constexpr uint32_t cb_S_in      = tt::CBIndex::c_5;
    constexpr uint32_t cb_sc1       = tt::CBIndex::c_6;
    constexpr uint32_t cb_sc128     = tt::CBIndex::c_7;
    constexpr uint32_t cb_eps       = tt::CBIndex::c_8;
    constexpr uint32_t cb_scratch   = tt::CBIndex::c_22;

    constexpr uint32_t bf16_tile_bytes   = 2048;
    constexpr uint32_t f32_tile_bytes    = 4096;
    constexpr uint32_t hist_page_bytes   = 3 * 384 * 4;  // 4608
    constexpr uint32_t convw_page_bytes  = 4 * 384 * 4;  // 6144
    constexpr uint32_t params_page_bytes = 136 * 4;      // 544

    const auto allp_acc   = TensorAccessor(allp_args,   allp_addr,   bf16_tile_bytes);
    const auto hist_acc   = TensorAccessor(hist_args,   hist_addr,   hist_page_bytes);
    const auto convw_acc  = TensorAccessor(convw_args,  convw_addr,  convw_page_bytes);
    const auto params_acc = TensorAccessor(params_args, params_addr, params_page_bytes);
    const auto S_acc      = TensorAccessor(S_args,      S_addr,      f32_tile_bytes);

    // Scratch layout (cb_scratch = 12 f32 pages = 48 KB):
    // [0..4607]      hist_old   (3 * 384 f32)
    // [4608..10751]  conv_w     (4 * 384 f32)
    // [10752..11295] params     (136 f32)
    // [11296..12831] qkv_new    (384 f32)
    // [12832..16927] b,a tiles  (2 bf16 tiles = 4096 B)
    // [16928..49695] 16 bf16 tiles (q[4], k[4], v[4], z[4] = 32768 B) -> ALL read in ONE burst!
    uint32_t scratch_base = get_write_ptr(cb_scratch);
    uint32_t hist_l1   = scratch_base;
    uint32_t convw_l1  = scratch_base + 4608;
    uint32_t params_l1 = scratch_base + 10752;
    uint32_t new_l1    = scratch_base + 11296;
    uint32_t ba_l1     = scratch_base + 12832;
    uint32_t qkvz_l1   = scratch_base + 16928;

    // 1. Kick off ALL async reads IMMEDIATELY in ONE batch (hist, conv_w, params, b, a, q, k, v, z, AND S[0..15]!)
    noc_async_read_page(h, hist_acc, hist_l1);
    noc_async_read_page(h, convw_acc, convw_l1);
    noc_async_read_page(h, params_acc, params_l1);
    noc_async_read_tile(384, allp_acc, ba_l1);
    noc_async_read_tile(385, allp_acc, ba_l1 + bf16_tile_bytes);
    for (uint32_t t = 0; t < 4; ++t) {
        noc_async_read_tile(4 * kh + t,        allp_acc, qkvz_l1 + (0 + t)  * bf16_tile_bytes);
        noc_async_read_tile(64 + 4 * kh + t,   allp_acc, qkvz_l1 + (4 + t)  * bf16_tile_bytes);
        noc_async_read_tile(128 + 4 * h + t,   allp_acc, qkvz_l1 + (8 + t)  * bf16_tile_bytes);
        noc_async_read_tile(256 + 4 * h + t,   allp_acc, qkvz_l1 + (12 + t) * bf16_tile_bytes);
    }

    // While all reads are in flight, fill constant tiles and zero cb_in_x / cb_in_w ONCE!
    fill_const_tile_f32(cb_sc1,   0x3f800000u);
    fill_const_tile_f32(cb_sc128, 0x3c000000u);
    fill_const_tile_f32(cb_eps,   0x358637bdu);

    // Zero all 4 tiles of cb_in_x and cb_in_w ONCE (they have capacity 4 tiles, reused 12 times!)
    {
        uint32_t* xp0 = reinterpret_cast<uint32_t*>(get_write_ptr(cb_in_x));
        uint32_t* wp0 = reinterpret_cast<uint32_t*>(get_write_ptr(cb_in_w));
        for (uint32_t t = 0; t < 4; ++t) {
            zero_tile_f32(xp0 + t * 1024);
            zero_tile_f32(wp0 + t * 1024);
        }
    }

    // Wait for metadata + all_p reads to complete
    noc_async_read_barrier();

    // Now start async DRAM read of S[0..15] (64 KB) while we process scalars & conv1d!
    cb_reserve_back(cb_S_in, 16);
    uint32_t S_ptr = get_write_ptr(cb_S_in);
    for (uint32_t idx = 0; idx < 16; ++idx) {
        noc_async_read_tile(h * 16 + idx, S_acc, S_ptr + idx * f32_tile_bytes);
    }

    // Extract q_new, k_new, v_new row 0 -> qkv_new[0..383]
    uint32_t* qkv_new = reinterpret_cast<uint32_t*>(new_l1);
    for (uint32_t t = 0; t < 12; ++t) {
        extract_row0_bf16_tile_to_f32(
            reinterpret_cast<const uint16_t*>(qkvz_l1 + t * bf16_tile_bytes),
            qkv_new + t * 32);
    }

    // Push scalars [a, dt_bias, exp_Alog, b]
    uint32_t ba_off = (h < 16) ? h : (256 + (h - 16));
    uint32_t b_bits = uint32_t(reinterpret_cast<const uint16_t*>(ba_l1)[ba_off]) << 16;
    uint32_t a_bits = uint32_t(reinterpret_cast<const uint16_t*>(ba_l1 + bf16_tile_bytes)[ba_off]) << 16;
    const uint32_t* params_u32 = reinterpret_cast<const uint32_t*>(params_l1);
    fill_const_tile_f32(cb_scalars, a_bits);
    fill_const_tile_f32(cb_scalars, params_u32[1]); // dt_bias
    fill_const_tile_f32(cb_scalars, params_u32[0]); // exp_Alog
    fill_const_tile_f32(cb_scalars, b_bits);

    // Push z (4 FP32 tiles, row 0 extracted from BF16 -> exact FP32!)
    cb_reserve_back(cb_z, 4);
    uint32_t z_ptr = get_write_ptr(cb_z);
    for (uint32_t t = 0; t < 4; ++t) {
        uint32_t* zt = reinterpret_cast<uint32_t*>(z_ptr + t * f32_tile_bytes);
        zero_tile_f32(zt);
        uint32_t tmp32[32];
        extract_row0_bf16_tile_to_f32(
            reinterpret_cast<const uint16_t*>(qkvz_l1 + (12 + t) * bf16_tile_bytes),
            tmp32);
        write_row0_only_f32(zt, tmp32);
    }
    cb_push_back(cb_z, 4);

    // Push norm_w (4 FP32 tiles)
    cb_reserve_back(cb_norm_w, 4);
    uint32_t nw_ptr = get_write_ptr(cb_norm_w);
    for (uint32_t t = 0; t < 4; ++t) {
        uint32_t* nwt = reinterpret_cast<uint32_t*>(nw_ptr + t * f32_tile_bytes);
        zero_tile_f32(nwt);
        write_row0_only_f32(nwt, params_u32 + 2 + t * 32);
    }
    cb_push_back(cb_norm_w, 4);

    // Stream 3 vectors x 4 taps into cb_in_x & cb_in_w (ONLY writing 32 words/tile — rows 1..31 already zero!)
    const uint32_t* hist_u32  = reinterpret_cast<const uint32_t*>(hist_l1);
    const uint32_t* convw_u32 = reinterpret_cast<const uint32_t*>(convw_l1);
    for (uint32_t vec = 0; vec < 3; ++vec) {
        uint32_t voff = vec * 128;
        for (uint32_t tap = 0; tap < 4; ++tap) {
            const uint32_t* x_src = (tap < 3) ? (hist_u32 + tap * 384 + voff) : (qkv_new + voff);
            const uint32_t* w_src = convw_u32 + tap * 384 + voff;
            cb_reserve_back(cb_in_x, 4);
            cb_reserve_back(cb_in_w, 4);
            uint32_t xp = get_write_ptr(cb_in_x);
            uint32_t wp = get_write_ptr(cb_in_w);
            for (uint32_t t = 0; t < 4; ++t) {
                write_row0_only_f32(reinterpret_cast<uint32_t*>(xp + t * f32_tile_bytes), x_src + t * 32);
                write_row0_only_f32(reinterpret_cast<uint32_t*>(wp + t * f32_tile_bytes), w_src + t * 32);
            }
            cb_push_back(cb_in_x, 4);
            cb_push_back(cb_in_w, 4);
        }
    }

    // Wait for S read to finish, push cb_S_in!
    noc_async_read_barrier();
    cb_push_back(cb_S_in, 16);

    // Update conv_hist in-place in DRAM
    uint32_t* h_mut = reinterpret_cast<uint32_t*>(hist_l1);
    for (uint32_t i = 0; i < 2 * 384; ++i) h_mut[i] = h_mut[i + 384];
    for (uint32_t i = 0; i < 384; ++i) h_mut[2 * 384 + i] = qkv_new[i];
    noc_async_write_page(h, hist_acc, hist_l1);
    noc_async_write_barrier();
}
