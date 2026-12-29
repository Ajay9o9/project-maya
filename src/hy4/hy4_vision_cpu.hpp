// Host-only Hy4 picture encoder. The caller owns the weights and supplies
// one layer at a time, in the same BF16 layout used for device uploads.
#pragma once

#include "hy4_vision.hpp"

#include <functional>

namespace hy4::vision_cpu {

struct Layer {
    const float *ln1w, *ln1b, *ln2w, *ln2b;
    const uint16_t* qkv;
    const float* bqkv;
    const uint16_t* output;
    const float* bias;
    const uint16_t* up;
    const float* b1;
    const uint16_t* down;
    const float* b2;
};

struct Weights {
    const float *patch, *patch_bias, *norm, *bias0, *bias2, *newline;
    const uint16_t *merge, *project;
    std::function<Layer(int)> layer;
};

// Patches are already normalized and h contains the interpolated position
// vectors. The output includes one newline embedding per merged patch row.
bool encode(const VisionGeo& geo, const Weights& weights, int gh, int gw, const std::vector<float>& patches,
            std::vector<float>& h, std::vector<float>& rows, std::string& err);

}  // namespace hy4::vision_cpu
