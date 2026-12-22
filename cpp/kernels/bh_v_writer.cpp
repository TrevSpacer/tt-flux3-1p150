// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).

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
