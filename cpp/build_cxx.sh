#!/usr/bin/env bash
# Copyright 2026 TrevSpacer
# SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
# No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
set -euo pipefail
SRC="$1"
OUT="$2"
shift 2 || true
ROOT="${FLUX3_CPP_ROOT:-$(cd "$(dirname "$0")" && pwd)}"
SDK="$ROOT/sdk/tt-metal"
DEPS="$ROOT/sdk/deps"
RT="$ROOT/runtime"

exec clang++ -std=c++20 -O3 -march=native -fPIC -Wno-c++11-narrowing -Wno-deprecated-declarations \
  -DTT_METAL_ARCH_BLACKHOLE -DPCRE2_CODE_UNIT_WIDTH=8 \
  -I"$ROOT/src" \
  -isystem "$SDK/tt_metal/api" \
  -isystem "$SDK/tt_metal/include" \
  -isystem "$SDK/tt_metal/hostdevcommon/api" \
  -isystem "$SDK/tt_metal/common" \
  -isystem "$SDK/tt_metal/fabric/api" \
  -isystem "$SDK/tt_metal/impl/allocator" \
  -isystem "$SDK/tt_stl" \
  -isystem "$SDK/ttnn/api" \
  -isystem "$SDK/ttnn/cpp" \
  -isystem "$DEPS/umd/device/api" \
  -isystem "$DEPS/fmt/include" \
  -isystem "$DEPS/spdlog/include" \
  -isystem "$DEPS/nlohmann_json/include" \
  -isystem "$DEPS/enchantum/enchantum/include" \
  -isystem "$DEPS/reflect" \
  -isystem "$DEPS/tt-logger/include" \
  -isystem "$DEPS/tracy/public" \
  -isystem "$DEPS/xtensor/include" \
  -isystem "$DEPS/xtl/include" \
  "$SRC" "$@" -o "$OUT" \
  -L"$RT/lib" -L"$RT/ext_libs" \
  -Wl,-rpath,"$RT/lib" -Wl,-rpath,"$RT/ext_libs" \
  -l:_ttnncpp.so -ltt_metal -ltt_stl -ltt-umd \
  -lpcre2-8 -lpng -ljpeg -lz -lpthread
