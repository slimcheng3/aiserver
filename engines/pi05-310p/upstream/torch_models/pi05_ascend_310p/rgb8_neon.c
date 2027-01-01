// Copyright (c) 2026 RoboFrame SIG, OpenHarmony Community.
// SPDX-License-Identifier: MulanPSL-2.0
// Licensed under the Mulan PSL v2.
// You can use this software according to the terms and conditions of the Mulan PSL v2.
// You may obtain a copy of Mulan PSL v2 at:
//     http://license.coscl.org.cn/MulanPSL2
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A
// PARTICULAR PURPOSE.
// See the Mulan PSL v2 for more details.
// Build with -fno-fast-math: callers require correctly rounded FP32 division.
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

static inline void store_channel(uint8x16_t bytes, float *out) {
    uint16x8_t lo = vmovl_u8(vget_low_u8(bytes));
    uint16x8_t hi = vmovl_u8(vget_high_u8(bytes));
    const float32x4_t divisor = vdupq_n_f32(255.0f);
    vst1q_f32(out, vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), divisor));
    vst1q_f32(out + 4, vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), divisor));
    vst1q_f32(out + 8, vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), divisor));
    vst1q_f32(out + 12, vdivq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), divisor));
}

void pi05_rgb8_chw_v1(const uint8_t *restrict src, float *restrict dst,
                      size_t height, size_t width, size_t row_stride) {
    const size_t plane = height * width;
    for (size_t y = 0; y < height; ++y) {
        const uint8_t *row = src + y * row_stride;
        float *r = dst + y * width;
        float *g = r + plane;
        float *b = g + plane;
        size_t x = 0;
        for (; x + 16 <= width; x += 16) {
            uint8x16x3_t rgb = vld3q_u8(row + 3 * x);
            store_channel(rgb.val[0], r + x);
            store_channel(rgb.val[1], g + x);
            store_channel(rgb.val[2], b + x);
        }
        for (; x < width; ++x) {
            r[x] = (float)row[3*x] / 255.0f;
            g[x] = (float)row[3*x+1] / 255.0f;
            b[x] = (float)row[3*x+2] / 255.0f;
        }
    }
}
