// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_oq = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ok = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ov = get_compile_time_arg_val(2);
    constexpr uint32_t St = get_compile_time_arg_val(3);
    constexpr uint32_t NH = get_compile_time_arg_val(4);
    constexpr uint32_t HD_T = get_compile_time_arg_val(5);
    constexpr uint32_t HGRP = get_compile_time_arg_val(6);
    constexpr uint32_t TGRP = HGRP * HD_T;
    constexpr auto oq_args = TensorAccessorArgs<7>();
    constexpr auto ok_args = TensorAccessorArgs<oq_args.next_compile_time_args_offset()>();
    constexpr auto ov_args = TensorAccessorArgs<ok_args.next_compile_time_args_offset()>();

    const uint32_t r_start = get_arg_val<uint32_t>(0);
    const uint32_t r_end = get_arg_val<uint32_t>(1);
    if (r_start >= r_end) return;

    const uint32_t tb_oq = get_tile_size(cb_oq);
    const uint32_t tb_ok = get_tile_size(cb_ok);
    const uint32_t tb_ov = get_tile_size(cb_ov);

    const auto oq_acc = TensorAccessor(oq_args, get_common_arg_val<uint32_t>(0), tb_oq);
    const auto ok_acc = TensorAccessor(ok_args, get_common_arg_val<uint32_t>(1), tb_ok);
    const auto ov_acc = TensorAccessor(ov_args, get_common_arg_val<uint32_t>(2), tb_ov);

    const uint32_t head_stride = St * HD_T;
    for (uint32_t r = r_start; r < r_end; ++r) {
        for (uint32_t hg = 0; hg < NH; hg += HGRP) {
            cb_wait_front(cb_oq, TGRP);
            uint32_t lq = get_read_ptr(cb_oq);
            for (uint32_t h = 0; h < HGRP; ++h) {
                uint32_t dst_base = (hg + h) * head_stride + r * HD_T;
                for (uint32_t c = 0; c < HD_T; ++c) {
                    noc_async_write_tile(dst_base + c, oq_acc, lq);
                    lq += tb_oq;
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_oq, TGRP);

            cb_wait_front(cb_ok, TGRP);
            uint32_t lk = get_read_ptr(cb_ok);
            for (uint32_t h = 0; h < HGRP; ++h) {
                uint32_t dst_base = (hg + h) * head_stride + r * HD_T;
                for (uint32_t c = 0; c < HD_T; ++c) {
                    noc_async_write_tile(dst_base + c, ok_acc, lk);
                    lk += tb_ok;
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_ok, TGRP);

            cb_wait_front(cb_ov, TGRP);
            uint32_t lv = get_read_ptr(cb_ov);
            for (uint32_t h = 0; h < HGRP; ++h) {
                uint32_t dst_base = (hg + h) * head_stride + r * HD_T;
                for (uint32_t c = 0; c < HD_T; ++c) {
                    noc_async_write_tile(dst_base + c, ov_acc, lv);
                    lv += tb_ov;
                }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_ov, TGRP);
        }
    }
}
