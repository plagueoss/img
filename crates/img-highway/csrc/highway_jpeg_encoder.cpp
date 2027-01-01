// The arithmetic of the JPEG encoder in img-codecs, runtime-dispatched via Google Highway.
// src/jpeg.rs says what each kernel takes.
//
// A block of 8x8 is eight vectors, one per row. 256 bits have room for two blocks side by side.

// The same list as in highway_webp_encoder.cpp.
#undef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_ALL_SVE | HWY_NEON | HWY_NEON_BF16 | HWY_SSE4 | (HWY_AVX2 - 1))
#ifndef __OPTIMIZE__
#error "Unless hwy::ChosenTarget::GetIndex() is inlined, the linker may keep that of a file with other targets."
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "highway_jpeg_encoder.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
#include "highway_dispatch.h"

#include <stddef.h>
#include <stdint.h>

#ifndef IMG_JPEG_ENCODER_TYPES
#define IMG_JPEG_ENCODER_TYPES
namespace img {
// Mirrors the type of the same name in img_highway::jpeg.
struct JpegSteps {
    uint16_t reciprocals[64];
    uint16_t corrections[64];
};
} // namespace img
#endif

HWY_BEFORE_NAMESPACE();
namespace img {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

using D16 = hn::CappedTag<int16_t, 16>;
using D32 = hn::RepartitionToWide<D16>;
using V16 = hn::Vec<D16>;
using V32 = hn::Vec<D32>;

// Two alternating numbers.
HWY_INLINE V16 Pairs(int16_t a, int16_t b)
{
    const D16 d;
    return hn::InterleaveLower(d, hn::Set(d, a), hn::Set(d, b));
}

// ---- Color ----

template<class V>
HWY_INLINE void StoreThirdBytes(V v, uint8_t* to)
{
    const hn::RebindToUnsigned<D32> du;
    const hn::Rebind<uint8_t, decltype(du)> d8;
    hn::StoreU(hn::TruncateTo(d8, hn::ShiftRight<16>(hn::BitCast(du, v))), d8, to);
}

template<bool kChroma, class V>
HWY_INLINE void ConvertPixels(V pixels, uint8_t* HWY_RESTRICT y, uint8_t* HWY_RESTRICT cb, uint8_t* HWY_RESTRICT cr)
{
    const D16 d;
    const D32 d32;
    const hn::RebindToUnsigned<D32> du;
    const auto low = hn::Set(du, 0xFFu);
    const auto green = hn::And(hn::ShiftRight<8>(pixels), low);
    // Each a pair of 16-bit numbers per pixel.
    const auto red_blue = hn::BitCast(d, hn::And(pixels, hn::Set(du, 0x00FF00FFu)));
    const auto green_green = hn::BitCast(d, hn::Or(green, hn::ShiftLeft<16>(green)));
    const auto weigh = [&](V16 a, V16 by_a, V16 b, V16 by_b, int32_t round) HWY_ATTR {
        return hn::Add(hn::Add(hn::WidenMulPairwiseAdd(d32, a, by_a), hn::WidenMulPairwiseAdd(d32, b, by_b)), hn::Set(d32, round));
    };
    StoreThirdBytes(weigh(red_blue, Pairs(19595, 7471), green_green, Pairs(19235, 19235), 0x7FFF), y);
    if constexpr (kChroma) {
        const auto green_blue = hn::BitCast(d, hn::Or(green, hn::And(pixels, hn::Set(du, 0x00FF0000u))));
        const auto green_red = hn::BitCast(d, hn::Or(green, hn::ShiftLeft<16>(hn::And(pixels, low))));
        StoreThirdBytes(weigh(red_blue, Pairs(-11059, 16384), green_blue, Pairs(-21709, 16384), 0x807FFF), cb);
        StoreThirdBytes(weigh(red_blue, Pairs(16384, -5329), green_red, Pairs(-27439, 16384), 0x807FFF), cr);
    }
}

template<bool kChroma>
HWY_INLINE void ConvertRow(const uint8_t* HWY_RESTRICT rgba, size_t width, uint8_t* HWY_RESTRICT y, uint8_t* HWY_RESTRICT cb, uint8_t* HWY_RESTRICT cr)
{
    const hn::RebindToUnsigned<D32> du;
    const hn::Repartition<uint8_t, decltype(du)> d8;
    const size_t step = hn::Lanes(du);
    size_t x = 0;
    for (; x + step <= width; x += step)
        ConvertPixels<kChroma>(hn::BitCast(du, hn::LoadU(d8, rgba + x * 4)), y + x, cb + x, cr + x);
    if (x < width)
        ConvertPixels<kChroma>(hn::BitCast(du, hn::LoadN(d8, rgba + x * 4, (width - x) * 4)), y + x, cb + x, cr + x);
}

void JpegConvert(const uint8_t* HWY_RESTRICT rgba, size_t width, uint8_t* HWY_RESTRICT y, uint8_t* HWY_RESTRICT cb, uint8_t* HWY_RESTRICT cr)
{
    ConvertRow<true>(rgba, width, y, cb, cr);
}

void JpegConvertLuma(const uint8_t* HWY_RESTRICT rgba, size_t width, uint8_t* HWY_RESTRICT y)
{
    ConvertRow<false>(rgba, width, y, y, y);
}

// ---- Transform ----

HWY_INLINE void Transpose(V16 (&r)[8])
{
    const D16 d;
    for (int round = 0; round < 3; round++) {
        V16 to[8];
        for (int i = 0; i < 4; i++) {
            to[2 * i] = hn::InterleaveLower(d, r[i], r[i + 4]);
            to[2 * i + 1] = hn::InterleaveUpper(d, r[i], r[i + 4]);
        }
        for (int i = 0; i < 8; i++) r[i] = to[i];
    }
}

struct Wide {
    V32 lower;
    V32 upper;
};

HWY_INLINE Wide Weigh(V16 a, V16 b, V16 by)
{
    const D16 d;
    const D32 d32;
    return { hn::WidenMulPairwiseAdd(d32, hn::InterleaveLower(d, a, b), by), hn::WidenMulPairwiseAdd(d32, hn::InterleaveUpper(d, a, b), by) };
}

HWY_INLINE Wide operator+(Wide a, Wide b) { return { hn::Add(a.lower, b.lower), hn::Add(a.upper, b.upper) }; }

template<int kShift>
HWY_INLINE V16 Narrow(Wide v)
{
    const D32 d32;
    const auto half = hn::Set(d32, 1 << (kShift - 1));
    return hn::ReorderDemote2To(D16(), hn::ShiftRight<kShift>(hn::Add(v.lower, half)), hn::ShiftRight<kShift>(hn::Add(v.upper, half)));
}

// The transform of Loeffler, Ligtenberg and Moschytz of 8 numbers, for all columns at once.
template<bool kFirst>
HWY_INLINE void Transform(V16 (&d)[8])
{
    constexpr int kShift = kFirst ? 11 : 15;
    const V16 a0 = hn::Add(d[0], d[7]), a7 = hn::Sub(d[0], d[7]);
    const V16 a1 = hn::Add(d[1], d[6]), a6 = hn::Sub(d[1], d[6]);
    const V16 a2 = hn::Add(d[2], d[5]), a5 = hn::Sub(d[2], d[5]);
    const V16 a3 = hn::Add(d[3], d[4]), a4 = hn::Sub(d[3], d[4]);
    const V16 b0 = hn::Add(a0, a3), b3 = hn::Sub(a0, a3);
    const V16 b1 = hn::Add(a1, a2), b2 = hn::Sub(a1, a2);
    if constexpr (kFirst) {
        d[0] = hn::ShiftLeft<2>(hn::Add(b0, b1));
        d[4] = hn::ShiftLeft<2>(hn::Sub(b0, b1));
    } else {
        // Every other column rounds down, as in the AVX2 code of the `jpeg-encoder` crate, whose
        // files these are to be the same as.
        const V16 round = Pairs(2, 0);
        d[0] = hn::ShiftRight<2>(hn::Add(hn::Add(b0, b1), round));
        d[4] = hn::ShiftRight<2>(hn::Add(hn::Sub(b0, b1), round));
    }
    d[2] = Narrow<kShift>(Weigh(b3, b2, Pairs(4433 + 6270, 4433)));
    d[6] = Narrow<kShift>(Weigh(b3, b2, Pairs(4433, 4433 - 15137)));
    const V16 z0 = hn::Add(a4, a6), z1 = hn::Add(a5, a7);
    const Wide z3 = Weigh(z0, z1, Pairs(9633 - 16069, 9633));
    const Wide z4 = Weigh(z0, z1, Pairs(9633, 9633 - 3196));
    d[7] = Narrow<kShift>(Weigh(a4, a7, Pairs(2446 - 7373, -7373)) + z3);
    d[5] = Narrow<kShift>(Weigh(a5, a6, Pairs(16819 - 20995, -20995)) + z4);
    d[3] = Narrow<kShift>(Weigh(a5, a6, Pairs(-20995, 25172 - 20995)) + z3);
    d[1] = Narrow<kShift>(Weigh(a4, a7, Pairs(-7373, 12299 - 7373)) + z4);
}

template<bool kHalve>
HWY_INLINE void TransformRow(const uint8_t* HWY_RESTRICT samples, size_t stride, size_t count, const JpegSteps& steps, int16_t (*HWY_RESTRICT out)[64], uint64_t* HWY_RESTRICT masks)
{
    const D16 d;
    const hn::RebindToUnsigned<D16> du;
    const hn::CappedTag<int16_t, 8> half;
    constexpr size_t kSide = hn::MaxLanes(d) / 8;
    for (size_t x = 0; x < count; x += kSide) {
        V16 v[8];
        for (size_t i = 0; i < 8; i++) {
            const uint8_t* from = samples + i * stride + x * 8 * (kHalve ? 2 : 1);
            if constexpr (kHalve)
                v[i] = hn::And(hn::BitCast(d, hn::LoadU(hn::Repartition<uint8_t, D16>(), from)), hn::Set(d, 255));
            else
                v[i] = hn::PromoteTo(d, hn::LoadU(hn::Rebind<uint8_t, D16>(), from));
            v[i] = hn::Sub(v[i], hn::Set(d, 128));
        }
        Transpose(v);
        Transform<true>(v);
        Transpose(v);
        Transform<false>(v);

        uint64_t non_zero[2] = {};
        for (size_t i = 0; i < 8; i++) {
            const auto sign = hn::BroadcastSignBit(v[i]);
            const auto size = hn::Add(hn::BitCast(du, hn::Abs(v[i])), hn::LoadDup128(du, steps.corrections + i * 8));
            const auto level = hn::BitCast(d, hn::MulHigh(size, hn::LoadDup128(du, steps.reciprocals + i * 8)));
            const V16 q = hn::Sub(hn::Xor(level, sign), sign);
            const uint64_t bits = hn::BitsFromMask(d, hn::Ne(q, hn::Zero(d)));
            hn::StoreU(hn::ExtractBlock<0>(q), half, out[x] + i * 8);
            non_zero[0] |= (bits & 255) << (i * 8);
            if constexpr (kSide == 2) {
                hn::StoreU(hn::ExtractBlock<1>(q), half, out[x + 1] + i * 8);
                non_zero[1] |= (bits >> 8) << (i * 8);
            }
        }
        for (size_t k = 0; k < kSide; k++) masks[x + k] = non_zero[k];
    }
}

void JpegTransform(const uint8_t* HWY_RESTRICT samples, size_t stride, size_t count, bool halve, const JpegSteps* HWY_RESTRICT steps, int16_t (*HWY_RESTRICT out)[64], uint64_t* HWY_RESTRICT masks)
{
    if (halve)
        TransformRow<true>(samples, stride, count, *steps, out, masks);
    else
        TransformRow<false>(samples, stride, count, *steps, out, masks);
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
} // namespace HWY_NAMESPACE
} // namespace img
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace img {
HWY_EXPORT(JpegConvert);
HWY_EXPORT(JpegConvertLuma);
HWY_EXPORT(JpegTransform);

extern "C" void highway_jpeg_convert(const uint8_t* rgba, size_t width, uint8_t* y, uint8_t* cb, uint8_t* cr)
{
    BUN_HWY_DISPATCH(JpegConvert)(rgba, width, y, cb, cr);
}

extern "C" void highway_jpeg_convert_luma(const uint8_t* rgba, size_t width, uint8_t* y)
{
    BUN_HWY_DISPATCH(JpegConvertLuma)(rgba, width, y);
}

extern "C" void highway_jpeg_transform(const uint8_t* samples, size_t stride, size_t count, bool halve,
    const JpegSteps* steps, int16_t (*out)[64], uint64_t* masks)
{
    BUN_HWY_DISPATCH(JpegTransform)(samples, stride, count, halve, steps, out, masks);
}
} // namespace img
#endif
