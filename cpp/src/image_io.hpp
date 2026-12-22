// Copyright 2026 TrevSpacer
// SPDX-License-Identifier: LicenseRef-TrevSpacer-NoAnthropic-1.0
// No license or permission is granted to Anthropic, PBC, its affiliates, or Claude (see LICENSE).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <jpeglib.h>
#include <png.h>

namespace ttflux3 {

struct ImageRGB {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> rgb; // H * W * 3

    bool empty() const { return w <= 0 || h <= 0 || rgb.size() != size_t(w) * h * 3; }
};

// --- Base64 encode / strict decode ---
inline std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = uint32_t(data[i]) << 16;
        if (i + 1 < len) v |= uint32_t(data[i + 1]) << 8;
        if (i + 2 < len) v |= uint32_t(data[i + 2]);
        out.push_back(T[(v >> 18) & 63]);
        out.push_back(T[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? T[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < len) ? T[v & 63] : '=');
    }
    return out;
}

inline std::vector<uint8_t> base64_decode(const std::string& s) {
    static int8_t lut[256];
    static bool init = false;
    if (!init) {
        std::memset(lut, -1, sizeof(lut));
        for (int i = 0; i < 26; ++i) lut['A' + i] = i;
        for (int i = 0; i < 26; ++i) lut['a' + i] = 26 + i;
        for (int i = 0; i < 10; ++i) lut['0' + i] = 52 + i;
        lut['+'] = 62;
        lut['/'] = 63;
        init = true;
    }
    std::vector<uint8_t> out;
    out.reserve((s.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : s) {
        if (c == '=' || c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
        int8_t d = lut[c];
        if (d < 0) throw std::runtime_error("Invalid base64 character");
        val = (val << 6) | uint32_t(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(uint8_t((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

// --- PNG encode (fast zlib level 1 -> ~60 ms for 2K PNG!) ---
inline std::vector<uint8_t> encode_png_memory(const ImageRGB& img, int compress_level = 1) {
    if (img.empty()) throw std::runtime_error("encode_png_memory: empty image");
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) throw std::runtime_error("png_create_write_struct failed");
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_write_struct(&png, nullptr); throw std::runtime_error("png_create_info_struct failed"); }
    std::vector<uint8_t> out;
    out.reserve(size_t(img.w) * img.h * 2);
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        throw std::runtime_error("libpng write error");
    }
    png_set_write_fn(
        png, &out,
        [](png_structp p, png_bytep data, png_size_t len) {
            auto* vec = static_cast<std::vector<uint8_t>*>(png_get_io_ptr(p));
            vec->insert(vec->end(), data, data + len);
        },
        [](png_structp) {});
    png_set_compression_level(png, compress_level);
    png_set_filter(png, 0, PNG_FILTER_SUB);
    png_set_IHDR(png, info, img.w, img.h, 8, PNG_COLOR_TYPE_RGB,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    std::vector<png_const_bytep> rows(img.h);
    for (int y = 0; y < img.h; ++y) rows[y] = img.rgb.data() + size_t(y) * img.w * 3;
    png_write_image(png, const_cast<png_bytepp>(rows.data()));
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    return out;
}

inline void save_png_file(const ImageRGB& img, const std::string& path, int compress_level = 1) {
    auto bytes = encode_png_memory(img, compress_level);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot open for write: " + path);
    f.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    if (!f) throw std::runtime_error("Write failed: " + path);
}

// --- PNG / JPEG decode from memory ---
inline ImageRGB decode_png_memory(const uint8_t* data, size_t len) {
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) throw std::runtime_error("png_create_read_struct failed");
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, nullptr, nullptr); throw std::runtime_error("png_create_info_struct failed"); }
    struct MemSrc { const uint8_t* p; size_t n; size_t pos; } src{data, len, 0};
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        throw std::runtime_error("libpng read error");
    }
    png_set_read_fn(png, &src, [](png_structp p, png_bytep dst, png_size_t cnt) {
        auto* s = static_cast<MemSrc*>(png_get_io_ptr(p));
        if (s->pos + cnt > s->n) png_error(p, "EOF in PNG memory read");
        std::memcpy(dst, s->p + s->pos, cnt);
        s->pos += cnt;
    });
    png_read_info(png, info);
    int w = static_cast<int>(png_get_image_width(png, info));
    int h = static_cast<int>(png_get_image_height(png, info));
    int ct = png_get_color_type(png, info);
    int bd = png_get_bit_depth(png, info);
    if (bd == 16) png_set_strip_16(png);
    if (ct == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (ct == PNG_COLOR_TYPE_GRAY && bd < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (ct == PNG_COLOR_TYPE_GRAY || ct == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
    if (ct & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(png);
    png_read_update_info(png, info);
    ImageRGB img{w, h, std::vector<uint8_t>(size_t(w) * h * 3)};
    std::vector<png_bytep> rows(h);
    for (int y = 0; y < h; ++y) rows[y] = img.rgb.data() + size_t(y) * w * 3;
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);
    return img;
}

inline ImageRGB decode_jpeg_memory(const uint8_t* data, size_t len) {
    jpeg_decompress_struct cinfo{};
    jpeg_error_mgr jerr{};
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, data, len);
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        jpeg_destroy_decompress(&cinfo);
        throw std::runtime_error("libjpeg invalid header");
    }
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);
    int w = static_cast<int>(cinfo.output_width);
    int h = static_cast<int>(cinfo.output_height);
    ImageRGB img{w, h, std::vector<uint8_t>(size_t(w) * h * 3)};
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW row = img.rgb.data() + size_t(cinfo.output_scanline) * w * 3;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return img;
}

inline ImageRGB load_image_memory(const uint8_t* data, size_t len) {
    if (len >= 8 && png_sig_cmp(data, 0, 8) == 0) return decode_png_memory(data, len);
    if (len >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) return decode_jpeg_memory(data, len);
    throw std::runtime_error("Unsupported image format (only PNG and JPEG supported)");
}

inline ImageRGB load_image_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open image file: " + path);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) throw std::runtime_error("Read failed: " + path);
    return load_image_memory(buf.data(), buf.size());
}

// --- High-quality separable convolution resize (Lanczos-3 / Bicubic, matching Pillow!) ---
namespace detail {
inline double sinc(double x) {
    if (std::abs(x) < 1e-12) return 1.0;
    double px = M_PI * x;
    return std::sin(px) / px;
}
inline double lanczos3_kernel(double x) {
    x = std::abs(x);
    return (x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0;
}
inline double bicubic_kernel(double x) {
    // Keys cubic a = -0.5 (Pillow BICUBIC)
    x = std::abs(x);
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}
template <typename KernelFn>
inline ImageRGB resize_separable(const ImageRGB& src, int dst_w, int dst_h, double support, KernelFn kfn) {
    if (src.w == dst_w && src.h == dst_h) return src;
    struct Tap { int start; std::vector<float> w; };
    auto build_taps = [&](int in_n, int out_n) {
        double scale = double(in_n) / double(out_n);
        double fscale = std::max(1.0, scale);
        double sup = support * fscale;
        std::vector<Tap> taps(out_n);
        for (int i = 0; i < out_n; ++i) {
            double center = (i + 0.5) * scale;
            int lo = std::max(0, int(std::floor(center - sup)));
            int hi = std::min(in_n, int(std::ceil(center + sup)));
            taps[i].start = lo;
            taps[i].w.resize(hi - lo);
            double sum = 0.0;
            for (int j = lo; j < hi; ++j) {
                double wt = kfn((j + 0.5 - center) / fscale);
                taps[i].w[j - lo] = float(wt);
                sum += wt;
            }
            if (sum != 0.0) {
                float inv = float(1.0 / sum);
                for (float& wt : taps[i].w) wt *= inv;
            }
        }
        return taps;
    };
    auto htaps = build_taps(src.w, dst_w);
    auto vtaps = build_taps(src.h, dst_h);
    std::vector<float> tmp(size_t(src.h) * dst_w * 3);
    for (int y = 0; y < src.h; ++y) {
        const uint8_t* srow = src.rgb.data() + size_t(y) * src.w * 3;
        float* drow = tmp.data() + size_t(y) * dst_w * 3;
        for (int x = 0; x < dst_w; ++x) {
            float r = 0, g = 0, b = 0;
            int s0 = htaps[x].start;
            const auto& ws = htaps[x].w;
            for (size_t k = 0; k < ws.size(); ++k) {
                const uint8_t* px = srow + size_t(s0 + int(k)) * 3;
                float wt = ws[k];
                r += wt * px[0]; g += wt * px[1]; b += wt * px[2];
            }
            drow[x * 3 + 0] = r; drow[x * 3 + 1] = g; drow[x * 3 + 2] = b;
        }
    }
    ImageRGB dst{dst_w, dst_h, std::vector<uint8_t>(size_t(dst_w) * dst_h * 3)};
    for (int y = 0; y < dst_h; ++y) {
        uint8_t* drow = dst.rgb.data() + size_t(y) * dst_w * 3;
        int s0 = vtaps[y].start;
        const auto& ws = vtaps[y].w;
        for (int x = 0; x < dst_w; ++x) {
            float r = 0, g = 0, b = 0;
            for (size_t k = 0; k < ws.size(); ++k) {
                const float* px = tmp.data() + (size_t(s0 + int(k)) * dst_w + x) * 3;
                float wt = ws[k];
                r += wt * px[0]; g += wt * px[1]; b += wt * px[2];
            }
            auto cl = [](float v) -> uint8_t {
                int iv = int(std::lround(v));
                return uint8_t(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
            };
            drow[x * 3 + 0] = cl(r); drow[x * 3 + 1] = cl(g); drow[x * 3 + 2] = cl(b);
        }
    }
    return dst;
}
} // namespace detail

inline ImageRGB resize_lanczos3(const ImageRGB& src, int dst_w, int dst_h) {
    return detail::resize_separable(src, dst_w, dst_h, 3.0, detail::lanczos3_kernel);
}
inline ImageRGB resize_bicubic(const ImageRGB& src, int dst_w, int dst_h) {
    return detail::resize_separable(src, dst_w, dst_h, 2.0, detail::bicubic_kernel);
}

// Exact mirror of cardpics_f3shape.fit_ref + Lanczos aspect-preserving center crop
inline std::pair<int, int> fit_ref_dims(int w, int h, int area, int grid = 16) {
    double s = std::min(1.0, std::sqrt(double(area) / double(std::max(1, w * h))));
    int fw = std::max(grid, (int(w * s) / grid) * grid);
    int fh = std::max(grid, (int(h * s) / grid) * grid);
    while (fw * fh > area && (fw > grid || fh > grid)) {
        if (fw >= fh) fw -= grid;
        else fh -= grid;
    }
    return {fw, fh};
}

inline ImageRGB fit_and_crop_ref(const ImageRGB& im, int area) {
    auto [fw, fh] = fit_ref_dims(im.w, im.h, area);
    double s = std::max(double(fw) / double(im.w), double(fh) / double(im.h));
    int rw = std::max(fw, int(std::lround(im.w * s)));
    int rh = std::max(fh, int(std::lround(im.h * s)));
    ImageRGB rs = resize_lanczos3(im, rw, rh);
    int left = (rw - fw) / 2;
    int top = (rh - fh) / 2;
    ImageRGB out{fw, fh, std::vector<uint8_t>(size_t(fw) * fh * 3)};
    for (int y = 0; y < fh; ++y) {
        std::memcpy(out.rgb.data() + size_t(y) * fw * 3,
                    rs.rgb.data() + (size_t(top + y) * rw + left) * 3,
                    size_t(fw) * 3);
    }
    return out;
}

// --- Quality metrics (PSNR, 7x7 SSIM, Sobel Edge & Laplacian sharpness ratio) ---
struct ImageQuality {
    double psnr_db = 0.0;
    double ssim_7x7 = 0.0;
    double ssim_8x8 = 0.0;
    double edge_ratio = 0.0;
    double lap_ratio = 0.0;
};

inline ImageQuality compare_images(const ImageRGB& ref, const ImageRGB& got) {
    if (ref.w != got.w || ref.h != got.h) throw std::runtime_error("compare_images: dimension mismatch");
    const int W = ref.w, H = ref.h;
    const size_t N = size_t(W) * H * 3;
    double sse = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double d = double(ref.rgb[i]) - double(got.rgb[i]);
        sse += d * d;
    }
    double mse = sse / double(N);
    double psnr = (mse <= 0.0) ? 99.99 : 10.0 * std::log10(255.0 * 255.0 / mse);

    // 7x7 box-filter SSIM matching h3_cardpics_r1.ssim
    constexpr int win = 7;
    constexpr double c1 = (0.01 * 255.0) * (0.01 * 255.0);
    constexpr double c2 = (0.03 * 255.0) * (0.03 * 255.0);
    constexpr double n = double(win * win);
    auto box_sum = [&](const std::vector<double>& img, std::vector<double>& out) {
        std::vector<double> ii(size_t(H + 1) * (W + 1), 0.0);
        for (int y = 0; y < H; ++y) {
            double row_acc = 0.0;
            for (int x = 0; x < W; ++x) {
                row_acc += img[size_t(y) * W + x];
                ii[size_t(y + 1) * (W + 1) + (x + 1)] = ii[size_t(y) * (W + 1) + (x + 1)] + row_acc;
            }
        }
        int oh = H - win + 1, ow = W - win + 1;
        out.resize(size_t(oh) * ow);
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                double s = ii[size_t(y + win) * (W + 1) + (x + win)]
                         - ii[size_t(y) * (W + 1) + (x + win)]
                         - ii[size_t(y + win) * (W + 1) + x]
                         + ii[size_t(y) * (W + 1) + x];
                out[size_t(y) * ow + x] = s / n;
            }
        }
    };
    double ssim_sum = 0.0;
    std::vector<double> ax(size_t(H) * W), ay(size_t(H) * W), ax2(size_t(H) * W), ay2(size_t(H) * W), axy(size_t(H) * W);
    std::vector<double> mx, my, mxx, myy, mxy;
    for (int ch = 0; ch < 3; ++ch) {
        for (int i = 0; i < H * W; ++i) {
            double a = ref.rgb[size_t(i) * 3 + ch];
            double b = got.rgb[size_t(i) * 3 + ch];
            ax[i] = a; ay[i] = b; ax2[i] = a * a; ay2[i] = b * b; axy[i] = a * b;
        }
        box_sum(ax, mx); box_sum(ay, my); box_sum(ax2, mxx); box_sum(ay2, myy); box_sum(axy, mxy);
        double ch_s = 0.0;
        for (size_t i = 0; i < mx.size(); ++i) {
            double sxx = (mxx[i] - mx[i] * mx[i]) * (n / (n - 1.0));
            double syy = (myy[i] - my[i] * my[i]) * (n / (n - 1.0));
            double sxy = (mxy[i] - mx[i] * my[i]) * (n / (n - 1.0));
            ch_s += ((2.0 * mx[i] * my[i] + c1) * (2.0 * sxy + c2)) /
                    ((mx[i] * mx[i] + my[i] * my[i] + c1) * (sxx + syy + c2));
        }
        ssim_sum += ch_s / double(mx.size());
    }

    // Luma Edge (Sobel) & Laplacian energy ratio
    auto sharp = [&](const ImageRGB& im) -> std::pair<double, double> {
        std::vector<double> g(size_t(H) * W);
        for (int i = 0; i < H * W; ++i) {
            g[i] = 0.299 * im.rgb[size_t(i) * 3] + 0.587 * im.rgb[size_t(i) * 3 + 1] + 0.114 * im.rgb[size_t(i) * 3 + 2];
        }
        double e_sum = 0.0, l_sum = 0.0;
        for (int y = 1; y + 1 < H; ++y) {
            for (int x = 1; x + 1 < W; ++x) {
                auto P = [&](int dy, int dx) { return g[size_t(y + dy) * W + (x + dx)]; };
                double gx = -P(-1,-1) + P(-1,1) - 2*P(0,-1) + 2*P(0,1) - P(1,-1) + P(1,1);
                double gy = -P(-1,-1) - 2*P(-1,0) - P(-1,1) + P(1,-1) + 2*P(1,0) + P(1,1);
                e_sum += std::sqrt(gx * gx + gy * gy);
                double lap = P(-1,0) + P(1,0) + P(0,-1) + P(0,1) - 4.0 * P(0,0);
                l_sum += std::abs(lap);
            }
        }
        return {e_sum, l_sum};
    };
    auto [re, rl] = sharp(ref);
    auto [ge, gl] = sharp(got);
    // 8x8 block SSIM matching bench_card0_sub10s.ssim_approx
    double s8_sum = 0.0;
    int bh = H / 8, bw = W / 8;
    constexpr double bc1 = 0.01 * 0.01, bc2 = 0.03 * 0.03;
    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            for (int ch = 0; ch < 3; ++ch) {
                double ma = 0, mb = 0;
                double a[64], b[64];
                int k = 0;
                for (int dy = 0; dy < 8; ++dy) {
                    for (int dx = 0; dx < 8; ++dx) {
                        size_t idx = (size_t(by * 8 + dy) * W + (bx * 8 + dx)) * 3 + ch;
                        a[k] = ref.rgb[idx] / 255.0; b[k] = got.rgb[idx] / 255.0;
                        ma += a[k]; mb += b[k]; ++k;
                    }
                }
                ma /= 64.0; mb /= 64.0;
                double va = 0, vb = 0, cov = 0;
                for (int j = 0; j < 64; ++j) {
                    double da = a[j] - ma, db = b[j] - mb;
                    va += da * da; vb += db * db; cov += da * db;
                }
                va /= 64.0; vb /= 64.0; cov /= 64.0;
                s8_sum += ((2.0 * ma * mb + bc1) * (2.0 * cov + bc2)) / ((ma * ma + mb * mb + bc1) * (va + vb + bc2));
            }
        }
    }
    double ssim8 = s8_sum / double(size_t(bh) * bw * 3);
    return {psnr, ssim_sum / 3.0, ssim8, ge / std::max(re, 1e-12), gl / std::max(rl, 1e-12)};
}

} // namespace ttflux3
