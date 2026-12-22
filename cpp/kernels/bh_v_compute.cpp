// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).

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
