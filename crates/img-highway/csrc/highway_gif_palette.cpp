// The learning step of the NeuQuant algorithm by Anthony Dekker (1994), runtime-dispatched via Google Highway.
// src/gif.rs says what it takes.

// The same list as in highway_webp_encoder.cpp.
#undef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_ALL_SVE | HWY_NEON | HWY_NEON_BF16 | HWY_SSE4 | (HWY_AVX2 - 1))
#ifndef __OPTIMIZE__
#error "Unless hwy::ChosenTarget::GetIndex() is inlined, the linker may keep that of a file with other targets."
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "highway_gif_palette.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
#include "highway_dispatch.h"

#include <float.h>
#include <stddef.h>
#include <stdint.h>

// The palette must not depend on whether the CPU can multiply and add at once. This is for Clang, which has no
// flag for it when it stands in for MSVC. GCC gets one from build.rs.
#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif

#ifndef IMG_GIF_PALETTE_TYPES
#define IMG_GIF_PALETTE_TYPES
namespace img {
constexpr size_t kNeurons = 256;
constexpr size_t kReach = 32;
// Mirrors the type of the same name in img_highway::gif.
struct Network {
    double colors[4][kNeurons];
    double bias[kNeurons];
    double frequency[kNeurons];
};
} // namespace img
#endif

HWY_BEFORE_NAMESPACE();
namespace img {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

using D = hn::CappedTag<double, 4>;
using V = hn::Vec<D>;

// The first of the lowest values so far in each lane. Members have no initializers, as the
// constructor that makes would not be compiled for the target.
struct Lowest {
    V value;
    V index;

    HWY_INLINE void Add(V v, V at)
    {
        const auto lower = hn::Lt(v, value);
        value = hn::IfThenElse(lower, v, value);
        index = hn::IfThenElse(lower, at, index);
    }

    HWY_INLINE size_t First() const
    {
        HWY_ALIGN double values[hn::MaxLanes(D())];
        HWY_ALIGN double indices[hn::MaxLanes(D())];
        hn::Store(value, D(), values);
        hn::Store(index, D(), indices);
        size_t best = 0;
        for (size_t i = 1; i < hn::Lanes(D()); i++) {
            if (values[i] < values[best] || (values[i] == values[best] && indices[i] < indices[best])) best = i;
        }
        return static_cast<size_t>(indices[best]);
    }
};

void GifLearn(Network* HWY_RESTRICT network, const double* HWY_RESTRICT color, double rate, const double* HWY_RESTRICT falloff, size_t radius)
{
    constexpr double kBeta = 1.0 / 1024.0;
    const D d;
    const size_t step = hn::Lanes(d);
    auto& colors = network->colors;

    // The closest neuron, and the closest with a handicap for those that often are.
    Lowest closest { hn::Set(d, DBL_MAX), hn::Zero(d) };
    Lowest winner = closest;
    V index = hn::Iota(d, 0);
    for (size_t i = 0; i < kNeurons; i += step) {
        const auto difference = [&](size_t channel) HWY_ATTR {
            return hn::Abs(hn::Sub(hn::LoadU(d, colors[channel] + i), hn::Set(d, color[channel])));
        };
        const V distance = hn::Add(hn::Add(hn::Add(difference(2), difference(0)), difference(1)), difference(3));
        const V bias = hn::LoadU(d, network->bias + i);
        const V frequency = hn::LoadU(d, network->frequency + i);
        closest.Add(distance, index);
        winner.Add(hn::Sub(distance, bias), index);
        const V less = hn::Sub(frequency, hn::Mul(hn::Set(d, kBeta), frequency));
        hn::StoreU(less, d, network->frequency + i);
        hn::StoreU(hn::Add(bias, less), d, network->bias + i);
        index = hn::Add(index, hn::Set(d, static_cast<double>(step)));
    }
    const size_t hit = closest.First();
    network->frequency[hit] += kBeta;
    network->bias[hit] -= 1.0;

    // Pulls the winner towards the color, and its neighbors less so.
    const size_t center = winner.First();
    const size_t start = center > radius ? center - radius + 1 : 1;
    const size_t end = HWY_MIN(center + radius, kNeurons);
    for (size_t channel = 0; channel < 4; channel++) {
        double* HWY_RESTRICT values = colors[channel];
        values[center] -= rate * (values[center] - color[channel]);
        if (radius == 0) continue;
        const V to = hn::Set(d, color[channel]);
        for (size_t i = start; i < end; i += step) {
            const size_t count = HWY_MIN(step, end - i);
            const V v = hn::LoadN(d, values + i, count);
            // The sum comes first, as a pointer past the end of `falloff` is not allowed.
            const V by = hn::LoadN(d, falloff + (kReach + i - center), count);
            hn::StoreN(hn::Sub(v, hn::Mul(by, hn::Sub(v, to))), d, values + i, count);
        }
    }
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
} // namespace HWY_NAMESPACE
} // namespace img
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace img {
HWY_EXPORT(GifLearn);

extern "C" void highway_gif_learn(Network* network, const double* color, double rate, const double* falloff, size_t radius)
{
    BUN_HWY_DISPATCH(GifLearn)(network, color, rate, falloff, radius);
}
} // namespace img
#endif
