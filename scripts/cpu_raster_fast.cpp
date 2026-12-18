// Optional CPU backend for cpu_raster.py. Same ABI as cpu_raster_blend.cpp.
// Adapted from Graphdeco's Gaussian rasterization rules, Copyright (C) 2023,
// Inria / GRAPHDECO research group. Non-commercial research/evaluation only.
// Build like the reference with -O3 -std=c++17 -fno-fast-math -ffp-contract=off.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace {
constexpr float cutoff = 1.f / 255.f;

struct Splat {
    float mx, my, a, b, c, alpha, rgb[3];
    int left, right;
    double slope, span2, falloff;
};

struct Pixel {
    float rgb[3] = {};
    float t = 1.f;
    bool done = false;
};
}

extern "C" int blend_tiles(
    int n, int height, int width, const float* means, const float* conics,
    const float* colors, const int32_t* rectangles, const int32_t* order,
    int order_count, int num_threads, float* output) {
    try {
        if (height < 0 || width < 0 || order_count < 0) return 2;
        if (!height || !width) return 0;
        std::vector<Splat> splats;
        splats.reserve(order_count);
        std::vector<std::vector<int>> rows(height);
        for (int j = 0; j < order_count; ++j) {
            const int id = order[j];
            if (id < 0 || id >= n) return 2;
            const auto* r = rectangles + 4 * id;
            const auto* c = conics + 4 * id;
            Splat s{means[2*id], means[2*id+1], c[0], c[1], c[2], c[3],
                    {colors[3*id], colors[3*id+1], colors[3*id+2]},
                    r[0]*16, std::min(width, r[2]*16), 0., -1., 0.};
            int top = r[1]*16, end = std::min(height, r[3]*16);
            // Clip the tile rectangle to an outer ellipse. For SPD conics
            // 2|b dx dy| <= a dx^2 + c dy^2. Subtracting 1e-5 times both
            // diagonal terms bounds roundoff of float subtraction, products
            // and summation (< 16 unit roundoffs times the diagonal sum).
            // Log threshold and scanline endpoints also round outwards.
            // Unusual inputs always traverse the full reference rectangle.
            const double A = s.a * .99999, B = s.b, C = s.c * .99999;
            const double det = A * C - B * B;
            if (A > 1.e-8 && A < 1.e5 && C > 1.e-8 && C < 1.e5 &&
                det > 1.e-4 * A*C && width <= 65536 && height <= 65536 &&
                std::abs(s.mx) <= 65536 && std::abs(s.my) <= 65536 &&
                s.alpha >= 0.f && s.alpha <= 1.f) {
                if (s.alpha < cutoff) continue;
                s.slope = B/A;
                s.span2 = (2. * std::log(255. * s.alpha) + .001) / A;
                s.falloff = det / (A*A);
                const double dy = std::sqrt(s.span2 / s.falloff) + .001;
                top = std::max(top, int(std::ceil(s.my - dy)));
                end = std::min(end, int(std::floor(s.my + dy)) + 1);
            }
            if (top >= end || s.left >= s.right) continue;
            const int index = int(splats.size());
            splats.push_back(s);
            for (int y = top; y < end; ++y) rows[y].push_back(index);
        }

        std::atomic<int> next_row{0};
        auto worker = [&]() {
            std::vector<Pixel> line(width);
            for (;;) {
                const int y = next_row.fetch_add(1, std::memory_order_relaxed);
                if (y >= height) break;
                std::fill(line.begin(), line.end(), Pixel{});
                // Each pixel still sees precisely the same front-to-back order.
                for (int j : rows[y]) {
                    const Splat& s = splats[j];
                    int left = s.left, right = s.right;
                    if (s.span2 >= 0.) {
                        const double dy = double(s.my) - y;
                        const double mid = s.mx + s.slope * dy;
                        const double span = std::sqrt(std::max(0.,s.span2 - s.falloff * dy * dy)) + .001;
                        if (mid + span < left || mid - span >= right) continue;
                        left = int(std::ceil(std::max(double(left), mid - span)));
                        right = int(std::floor(std::min(double(right-1), mid + span))) + 1;
                    }
                    const float dy = s.my - float(y);
                    for (int x = left; x < right; ++x) {
                        Pixel& p = line[x];
                        if (p.done) continue;
                        const float dx = s.mx - float(x);
                        const float power = -0.5f * (s.a * dx * dx + s.c * dy * dy)
                                            - s.b * dx * dy;
                        if (power > 0.f) continue;
                        const float alpha = std::min(0.99f, s.alpha * std::exp(power));
                        if (alpha < cutoff) continue;
                        const float next_T = p.t * (1.f - alpha);
                        if (next_T < 0.0001f) {
                            p.done = true;
                            continue; // The terminating Gaussian is not blended.
                        }
                        for (int ch = 0; ch < 3; ++ch)
                            p.rgb[ch] += s.rgb[ch] * alpha * p.t;
                        p.t = next_T;
                    }
                }
                for (int x = 0; x < width; ++x) {
                    float* dst = output + 3 * (y * width + x);
                    for (int ch = 0; ch < 3; ++ch)
                        dst[ch] = line[x].rgb[ch] + line[x].t;
                }
            }
        };
        num_threads = std::max(1, std::min(num_threads, height));
        std::vector<std::thread> threads;
        for (int i = 1; i < num_threads; ++i) threads.emplace_back(worker);
        worker();
        for (auto& thread : threads) thread.join();
        return 0;
    } catch (...) { return 1; }
}
