// CPU diagnostic adaptation of Graphdeco's Gaussian rasterization rules.
// Reference: AvatarPointillist-original/gaussian_avatar/submodules/
// diff-gaussian-rasterization/cuda_rasterizer/{forward.cu,auxiliary.h}.
// Original algorithm: Copyright (C) 2023, Inria / GRAPHDECO research group.
// Intended for non-commercial research/evaluation, consistent with its license.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

extern "C" int blend_tiles(
    int n, int height, int width, const float* means, const float* conics,
    const float* colors, const int32_t* rectangles, const int32_t* order,
    int order_count, int num_threads, float* output) {
    try {
        const int gx = (width + 15) / 16, gy = (height + 15) / 16;
        std::vector<std::vector<int32_t>> tiles(gx * gy);
        // order is a stable ascending sort of positive float32 camera depths.
        // Positive float depths have the same order as CUDA's uint32 bit keys.
        for (int j = 0; j < order_count; ++j) {
            const int id = order[j];
            if (id < 0 || id >= n) return 2;
            const int32_t* r = rectangles + 4 * id;
            for (int y = r[1]; y < r[3]; ++y)
                for (int x = r[0]; x < r[2]; ++x)
                    tiles[y * gx + x].push_back(id);
        }
        std::atomic<int> next_tile{0};
        auto worker = [&]() {
            for (;;) {
                const int tile_id = next_tile.fetch_add(1, std::memory_order_relaxed);
                if (tile_id >= gx * gy) break;
                const int x0 = (tile_id % gx) * 16, y0 = (tile_id / gx) * 16;
                const auto& ids = tiles[tile_id];
                for (int y = y0; y < std::min(y0 + 16, height); ++y) {
                    for (int x = x0; x < std::min(x0 + 16, width); ++x) {
                        float transmittance = 1.0f;
                        float rgb[3] = {0.0f, 0.0f, 0.0f};
                        for (const int id : ids) {
                            const float dx = means[2 * id] - float(x);
                            const float dy = means[2 * id + 1] - float(y);
                            const float* c = conics + 4 * id;
                            const float power = -0.5f * (c[0] * dx * dx + c[2] * dy * dy)
                                                - c[1] * dx * dy;
                            if (power > 0.0f) continue;
                            const float alpha = std::min(0.99f, c[3] * std::exp(power));
                            if (alpha < 1.0f / 255.0f) continue;
                            const float next_T = transmittance * (1.0f - alpha);
                            // Match CUDA: the Gaussian triggering this exit is not blended.
                            if (next_T < 0.0001f) break;
                            for (int ch = 0; ch < 3; ++ch)
                                rgb[ch] += colors[3 * id + ch] * alpha * transmittance;
                            transmittance = next_T;
                        }
                        float* dst = output + 3 * (y * width + x);
                        for (int ch = 0; ch < 3; ++ch)
                            dst[ch] = rgb[ch] + transmittance;  // White background.
                    }
                }
            }
        };
        num_threads = std::max(1, std::min(num_threads, gx * gy));
        std::vector<std::thread> threads;
        for (int i = 1; i < num_threads; ++i) threads.emplace_back(worker);
        worker();
        for (auto& thread : threads) thread.join();
        return 0;
    } catch (...) { return 1; }
}
