// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/log1p.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"

void kernel_main() {
    constexpr uint32_t cb_in_x      = tt::CBIndex::c_0;
    constexpr uint32_t cb_in_w      = tt::CBIndex::c_1;
    constexpr uint32_t cb_z         = tt::CBIndex::c_2;
    constexpr uint32_t cb_norm_w    = tt::CBIndex::c_3;
    constexpr uint32_t cb_scalars   = tt::CBIndex::c_4;
    constexpr uint32_t cb_S_in      = tt::CBIndex::c_5;
    constexpr uint32_t cb_sc1       = tt::CBIndex::c_6;
    constexpr uint32_t cb_sc128     = tt::CBIndex::c_7;
    constexpr uint32_t cb_eps       = tt::CBIndex::c_8;
    constexpr uint32_t cb_q         = tt::CBIndex::c_9;
    constexpr uint32_t cb_k         = tt::CBIndex::c_10;
    constexpr uint32_t cb_v         = tt::CBIndex::c_11;
    constexpr uint32_t cb_d         = tt::CBIndex::c_12;
    constexpr uint32_t cb_beta      = tt::CBIndex::c_13;
    constexpr uint32_t cb_k_col     = tt::CBIndex::c_14;
    constexpr uint32_t cb_delta     = tt::CBIndex::c_15;
    constexpr uint32_t cb_out_f32   = tt::CBIndex::c_16;
    constexpr uint32_t cb_tmp       = tt::CBIndex::c_17; // ALWAYS 4-tile aligned!
    constexpr uint32_t cb_tmp2      = tt::CBIndex::c_18; // ALWAYS 4-tile aligned!
    constexpr uint32_t cb_stmp      = tt::CBIndex::c_19; // ALWAYS 1-tile aligned!
    constexpr uint32_t cb_S_out     = tt::CBIndex::c_20;
    constexpr uint32_t cb_out_bf16  = tt::CBIndex::c_21;
    constexpr uint32_t cb_red1      = tt::CBIndex::c_23; // ALWAYS 1-tile aligned!

    constexpr uint32_t INV_SQRT_128_BITS = 0x3db504f3u;
    constexpr uint32_t ONE_F32_BITS      = 0x3f800000u;
    constexpr uint32_t TWENTY_F32_BITS   = 0x41a00000u;
    constexpr uint32_t EPS_1E6_BITS      = 0x358637bdu;

    compute_kernel_hw_startup(cb_in_x, cb_in_w, cb_tmp);

    cb_wait_front(cb_sc1, 1);
    cb_wait_front(cb_sc128, 1);
    cb_wait_front(cb_eps, 1);

    // 1. d = exp(-exp_Alog * softplus(a + dt_bias)), beta = sigmoid(b)
    cb_wait_front(cb_scalars, 4);
    reconfig_data_format_srca(cb_scalars);
    pack_reconfig_data_format(cb_d);
    copy_init(cb_scalars);
    cb_reserve_back(cb_d, 1);
    cb_reserve_back(cb_beta, 1);
    tile_regs_acquire();
    copy_tile(cb_scalars, 0, 0);
    copy_tile(cb_scalars, 1, 1);
    copy_tile(cb_scalars, 2, 2);
    copy_tile(cb_scalars, 3, 3);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    // Accurate softplus: relu(x) + log1p(exp(-|x|)) (avoids stock SFPU softplus 0-clamp below -6!)
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(0, 1); // dst1 = x
    relu_tile_init();
    relu_tile(0);                                // dst0 = relu(x)
    abs_tile_init();
    abs_tile(1);                                 // dst1 = |x|
    negative_tile_init();
    negative_tile(1);                            // dst1 = -|x|
    exp_tile_init();
    exp_tile(1);                                 // dst1 = exp(-|x|)
    log1p_tile_init();
    log1p_tile(1);                               // dst1 = log1p(exp(-|x|))
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);                    // dst0 = softplus(x)
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);
    negative_tile_init();
    negative_tile(0);
    exp_tile_init();
    exp_tile(0);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false>(3);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_d);
    pack_tile(3, cb_beta);
    tile_regs_release();
    cb_push_back(cb_d, 1);
    cb_push_back(cb_beta, 1);
    cb_pop_front(cb_scalars, 4);
    cb_wait_front(cb_d, 1);
    cb_wait_front(cb_beta, 1);

    // 2. 4-tap conv1d + SiLU for q, k, v (all Float32 CBs, 2 tiles/acquire on tap 0!)
    const uint32_t out_cbs[3] = {cb_q, cb_k, cb_v};
    reconfig_data_format_srca(cb_in_x);
    pack_reconfig_data_format(cb_tmp);
    for (uint32_t vec = 0; vec < 3; ++vec) {
        for (uint32_t tap = 0; tap < 4; ++tap) {
            cb_wait_front(cb_in_x, 4);
            cb_wait_front(cb_in_w, 4);
            uint32_t acc_in_cb  = (tap == 1 || tap == 3) ? cb_tmp : cb_tmp2;
            uint32_t acc_out_cb = (tap == 0 || tap == 2) ? cb_tmp : ((tap == 1) ? cb_tmp2 : out_cbs[vec]);
            if (tap > 0) cb_wait_front(acc_in_cb, 4);
            cb_reserve_back(acc_out_cb, 4);

            if (tap == 0) {
                for (uint32_t t = 0; t < 4; t += 2) {
                    tile_regs_acquire();
                    copy_init(cb_in_x);
                    copy_tile(cb_in_x, t,     0);
                    copy_tile(cb_in_w, t,     1);
                    copy_tile(cb_in_x, t + 1, 2);
                    copy_tile(cb_in_w, t + 1, 3);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    mul_binary_tile(2, 3, 2);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, acc_out_cb);
                    pack_tile(2, acc_out_cb);
                    tile_regs_release();
                }
            } else {
                for (uint32_t t = 0; t < 4; ++t) {
                    tile_regs_acquire();
                    copy_init(cb_in_x);
                    copy_tile(cb_in_x, t, 0);
                    copy_tile(cb_in_w, t, 1);
                    copy_tile(acc_in_cb, t, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    add_binary_tile_init();
                    add_binary_tile(0, 2, 0);
                    if (tap == 3) {
                        silu_tile_init();
                        silu_tile(0);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, acc_out_cb);
                    tile_regs_release();
                }
            }
            cb_push_back(acc_out_cb, 4);
            if (tap > 0) cb_pop_front(acc_in_cb, 4);
            cb_pop_front(cb_in_x, 4);
            cb_pop_front(cb_in_w, 4);
        }
    }
    cb_wait_front(cb_q, 4);
    cb_wait_front(cb_k, 4);
    cb_wait_front(cb_v, 4);

    // 3. Exact FP32 L2-norm on q (with * 1/sqrt(128)) and k (using cb_red1 so cb_tmp stays 4-tile aligned!)
    auto l2_norm_4tiles = [&](uint32_t cb_vec, bool apply_q_scale) {
        reconfig_data_format_srca(cb_vec);
        pack_reconfig_data_format(cb_red1);
        cb_reserve_back(cb_red1, 1);
        tile_regs_acquire();
        copy_init(cb_vec);
        copy_tile(cb_vec, 0, 0);
        copy_tile(cb_vec, 1, 1);
        copy_tile(cb_vec, 2, 2);
        copy_tile(cb_vec, 3, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 0);
        mul_binary_tile(1, 1, 1);
        mul_binary_tile(2, 2, 2);
        mul_binary_tile(3, 3, 3);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_red1);
        tile_regs_release();
        cb_push_back(cb_red1, 1);
        cb_wait_front(cb_red1, 1);

        reconfig_data_format(cb_red1, cb_sc1);
        pack_reconfig_data_format(cb_stmp);
        cb_reserve_back(cb_stmp, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, cb_stmp);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, 0, 0, 0);
        reduce_uninit();
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_1E6_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        if (apply_q_scale) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_SQRT_128_BITS);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_stmp);
        tile_regs_release();
        cb_push_back(cb_stmp, 1);
        cb_pop_front(cb_red1, 1);
        cb_wait_front(cb_stmp, 1);

        reconfig_data_format(cb_vec, cb_stmp);
        pack_reconfig_data_format(cb_tmp);
        cb_reserve_back(cb_tmp, 4);
        mul_bcast_cols_init(cb_vec, cb_stmp);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; ++t) mul_tiles_bcast_cols(cb_vec, cb_stmp, t, 0, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; ++t) pack_tile(t, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 4);
        cb_pop_front(cb_stmp, 1);
        cb_pop_front(cb_vec, 4);
        cb_wait_front(cb_tmp, 4);

        reconfig_data_format_srca(cb_tmp);
        pack_reconfig_data_format(cb_vec);
        cb_reserve_back(cb_vec, 4);
        copy_init(cb_tmp);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; ++t) copy_tile(cb_tmp, t, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; ++t) pack_tile(t, cb_vec);
        tile_regs_release();
        cb_push_back(cb_vec, 4);
        cb_pop_front(cb_tmp, 4);
        cb_wait_front(cb_vec, 4);
    };

    l2_norm_4tiles(cb_q, true);
    l2_norm_4tiles(cb_k, false);

    // 4. qk = sum(q * k) -> cb_stmp[0], k_col = transpose_tile(k) -> cb_k_col[0..3]
    reconfig_data_format_srca(cb_q);
    pack_reconfig_data_format(cb_red1);
    cb_reserve_back(cb_red1, 1);
    tile_regs_acquire();
    copy_init(cb_q);
    copy_tile(cb_q, 0, 0); copy_tile(cb_k, 0, 1);
    copy_tile(cb_q, 1, 2); copy_tile(cb_k, 1, 3);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(2, 3, 2);
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);
    copy_init(cb_q);
    copy_tile(cb_q, 2, 1); copy_tile(cb_k, 2, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    copy_init(cb_q);
    copy_tile(cb_q, 3, 1); copy_tile(cb_k, 3, 2);
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_red1);
    tile_regs_release();
    cb_push_back(cb_red1, 1);
    cb_wait_front(cb_red1, 1);

    reconfig_data_format(cb_red1, cb_sc1);
    pack_reconfig_data_format(cb_stmp);
    cb_reserve_back(cb_stmp, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, cb_stmp);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc1, 0, 0, 0);
    reduce_uninit();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_stmp);
    tile_regs_release();
    cb_push_back(cb_stmp, 1);
    cb_pop_front(cb_red1, 1);
    cb_wait_front(cb_stmp, 1);

    reconfig_data_format_srca(cb_k);
    pack_reconfig_data_format(cb_k_col);
    cb_reserve_back(cb_k_col, 4);
    transpose_init(cb_k);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4; ++t) transpose_tile(cb_k, t, t);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < 4; ++t) pack_tile(t, cb_k_col);
    tile_regs_release();
    cb_push_back(cb_k_col, 4);
    cb_wait_front(cb_k_col, 4);

    // 5. Wait for S[4x4], compute qS -> cb_tmp[0..3] and kS -> cb_tmp2[0..3]
    cb_wait_front(cb_S_in, 16);
    reconfig_data_format(cb_q, cb_S_in);
    pack_reconfig_data_format(cb_tmp);
    matmul_init(cb_q, cb_S_in);

    cb_reserve_back(cb_tmp, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c)
        for (uint32_t r = 0; r < 4; ++r)
            matmul_tiles(cb_q, cb_S_in, r, r * 4 + c, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 4);

    cb_reserve_back(cb_tmp2, 4);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c)
        for (uint32_t r = 0; r < 4; ++r)
            matmul_tiles(cb_k, cb_S_in, r, r * 4 + c, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp2);
    tile_regs_release();
    cb_push_back(cb_tmp2, 4);

    cb_wait_front(cb_tmp, 4);
    cb_wait_front(cb_tmp2, 4);

    // 6. delta = beta * (v - d * kS) -> cb_delta[0..3]
    cb_reserve_back(cb_delta, 4);
    reconfig_data_format_srca(cb_tmp2);
    pack_reconfig_data_format(cb_delta);
    for (uint32_t c = 0; c < 4; ++c) {
        tile_regs_acquire();
        copy_init(cb_tmp2);
        copy_tile(cb_tmp2, c, 0);
        copy_tile(cb_d, 0, 1);
        copy_tile(cb_v, c, 2);
        copy_tile(cb_beta, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        sub_binary_tile_init();
        sub_binary_tile(2, 0, 0);
        mul_binary_tile_init();
        mul_binary_tile(0, 3, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_delta);
        tile_regs_release();
    }
    cb_push_back(cb_delta, 4);
    cb_pop_front(cb_tmp2, 4);
    cb_wait_front(cb_delta, 4);

    // 7. out = d * qS + qk * delta -> cb_out_f32[0..3]
    reconfig_data_format(cb_delta, cb_stmp);
    pack_reconfig_data_format(cb_tmp2);
    cb_reserve_back(cb_tmp2, 4);
    mul_bcast_cols_init(cb_delta, cb_stmp);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles_bcast_cols(cb_delta, cb_stmp, c, 0, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp2);
    tile_regs_release();
    cb_push_back(cb_tmp2, 4);
    cb_pop_front(cb_stmp, 1);
    cb_wait_front(cb_tmp2, 4);

    cb_reserve_back(cb_out_f32, 4);
    reconfig_data_format_srca(cb_tmp);
    pack_reconfig_data_format(cb_out_f32);
    for (uint32_t c = 0; c < 4; ++c) {
        tile_regs_acquire();
        copy_init(cb_tmp);
        copy_tile(cb_tmp, c, 0);
        copy_tile(cb_d, 0, 1);
        copy_tile(cb_tmp2, c, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out_f32);
        tile_regs_release();
    }
    cb_push_back(cb_out_f32, 4);
    cb_pop_front(cb_tmp, 4);
    cb_pop_front(cb_tmp2, 4);
    cb_wait_front(cb_out_f32, 4);

    // 8. S_new[r, c] = d * S[r, c] + k_col[r] @ delta[c] -> cb_S_out (2 tiles per acquire!)
    for (uint32_t r = 0; r < 4; ++r) {
        reconfig_data_format(cb_k_col, cb_delta);
        pack_reconfig_data_format(cb_tmp);
        matmul_init(cb_k_col, cb_delta);
        cb_reserve_back(cb_tmp, 4);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; ++c) matmul_tiles(cb_k_col, cb_delta, r, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp);
        tile_regs_release();
        cb_push_back(cb_tmp, 4);
        cb_wait_front(cb_tmp, 4);

        cb_reserve_back(cb_S_out, 4);
        reconfig_data_format_srca(cb_S_in);
        pack_reconfig_data_format(cb_S_out);
        for (uint32_t c = 0; c < 4; c += 2) {
            tile_regs_acquire();
            copy_init(cb_S_in);
            copy_tile(cb_S_in, r * 4 + c,     0);
            copy_tile(cb_S_in, r * 4 + c + 1, 1);
            copy_tile(cb_d,    0,             2);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 2, 1);
            copy_init(cb_tmp);
            copy_tile(cb_tmp, c,     2);
            copy_tile(cb_tmp, c + 1, 3);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            add_binary_tile(1, 3, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_S_out);
            pack_tile(1, cb_S_out);
            tile_regs_release();
        }
        cb_push_back(cb_S_out, 4);
        cb_pop_front(cb_tmp, 4);
    }

    // 9. Gated RMSNorm: rms_norm(out, norm_w, 1e-6) * silu(z) -> cb_out_bf16[0..3]
    reconfig_data_format_srca(cb_out_f32);
    pack_reconfig_data_format(cb_red1);
    cb_reserve_back(cb_red1, 1);
    tile_regs_acquire();
    copy_init(cb_out_f32);
    copy_tile(cb_out_f32, 0, 0);
    copy_tile(cb_out_f32, 1, 1);
    copy_tile(cb_out_f32, 2, 2);
    copy_tile(cb_out_f32, 3, 3);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 0);
    mul_binary_tile(1, 1, 1);
    mul_binary_tile(2, 2, 2);
    mul_binary_tile(3, 3, 3);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_red1);
    tile_regs_release();
    cb_push_back(cb_red1, 1);
    cb_wait_front(cb_red1, 1);

    reconfig_data_format(cb_red1, cb_sc128);
    pack_reconfig_data_format(cb_stmp);
    cb_reserve_back(cb_stmp, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc128, cb_stmp);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_red1, cb_sc128, 0, 0, 0);
    reduce_uninit();
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_1E6_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_stmp);
    tile_regs_release();
    cb_push_back(cb_stmp, 1);
    cb_pop_front(cb_red1, 1);
    cb_wait_front(cb_stmp, 1);

    reconfig_data_format(cb_out_f32, cb_stmp);
    pack_reconfig_data_format(cb_tmp);
    cb_reserve_back(cb_tmp, 4);
    mul_bcast_cols_init(cb_out_f32, cb_stmp);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4; ++c) mul_tiles_bcast_cols(cb_out_f32, cb_stmp, c, 0, c);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = 0; c < 4; ++c) pack_tile(c, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 4);
    cb_pop_front(cb_stmp, 1);
    cb_wait_front(cb_tmp, 4);

    cb_wait_front(cb_norm_w, 4);
    cb_wait_front(cb_z, 4);
    cb_reserve_back(cb_out_bf16, 4);
    reconfig_data_format_srca(cb_tmp);
    pack_reconfig_data_format(cb_out_bf16);
    for (uint32_t c = 0; c < 4; ++c) {
        tile_regs_acquire();
        copy_init(cb_tmp);
        copy_tile(cb_tmp, c, 0);
        copy_tile(cb_norm_w, c, 1);
        copy_tile(cb_z, c, 2);
        silu_tile_init();
        silu_tile(2);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        mul_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out_bf16);
        tile_regs_release();
    }
    cb_push_back(cb_out_bf16, 4);

    cb_pop_front(cb_tmp, 4);
    cb_pop_front(cb_norm_w, 4);
    cb_pop_front(cb_z, 4);
    cb_pop_front(cb_out_f32, 4);
    cb_pop_front(cb_delta, 4);
    cb_pop_front(cb_k_col, 4);
    cb_pop_front(cb_S_in, 16);
    cb_pop_front(cb_d, 1);
    cb_pop_front(cb_beta, 1);
    cb_pop_front(cb_q, 4);
    cb_pop_front(cb_k, 4);
    cb_pop_front(cb_v, 4);
    cb_pop_front(cb_sc1, 1);
    cb_pop_front(cb_sc128, 1);
    cb_pop_front(cb_eps, 1);
}
