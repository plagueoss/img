//! Color conversion, transform and quantization for JPEG.

/// How to divide by the steps of a quantization table, which leaves out the factor of 8 that the
/// transform adds: `(size + correction) * reciprocal >> 16`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Steps {
    pub reciprocals: [u16; 64],
    pub corrections: [u16; 64],
}

/// Rows of samples and lists of blocks have room for a multiple of this many blocks.
pub const BLOCK_STEP: usize = 2;

/// Rows of converted pixels have room for a multiple of this many.
pub const PIXEL_STEP: usize = 8;

unsafe extern "C" {
    fn highway_jpeg_convert(rgba: *const u8, width: usize, y: *mut u8, cb: *mut u8, cr: *mut u8);
    fn highway_jpeg_convert_luma(rgba: *const u8, width: usize, y: *mut u8);
    fn highway_jpeg_transform(
        samples: *const u8,
        stride: usize,
        count: usize,
        halve: bool,
        steps: &Steps,
        out: *mut [i16; 64],
        masks: *mut u64,
    );
}

/// A row of pixels to luma, and to chroma if there is somewhere to put it.
#[inline]
pub fn convert(rgba: &[[u8; 4]], y: &mut [u8], chroma: Option<[&mut [u8]; 2]>) {
    let padded = rgba.len().next_multiple_of(PIXEL_STEP);
    assert!(y.len() >= padded);
    let from = rgba.as_ptr().cast();
    match chroma {
        Some([cb, cr]) => {
            assert!(cb.len() >= padded && cr.len() >= padded);
            // SAFETY: the kernel reads `rgba` and writes no more than asserted above.
            unsafe {
                highway_jpeg_convert(
                    from,
                    rgba.len(),
                    y.as_mut_ptr(),
                    cb.as_mut_ptr(),
                    cr.as_mut_ptr(),
                );
            }
        }
        // SAFETY: the kernel reads `rgba` and writes no more than asserted above.
        None => unsafe { highway_jpeg_convert_luma(from, rgba.len(), y.as_mut_ptr()) },
    }
}

/// The quantized coefficients of `count` blocks side by side, row by row, and for each block which
/// ones are not zero. With `halve` it takes every other sample. The rows start `stride` apart.
#[inline]
pub fn transform(
    samples: &[u8],
    stride: usize,
    count: usize,
    halve: bool,
    steps: &Steps,
    out: &mut [[i16; 64]],
    masks: &mut [u64],
) {
    // A `count` that is too large fails the assertions, rather than wrap around to pass them.
    let padded = count.div_ceil(BLOCK_STEP).saturating_mul(BLOCK_STEP);
    let width = padded.saturating_mul(if halve { 16 } else { 8 });
    assert!(width <= stride && samples.len() / 8 >= stride);
    assert!(out.len() >= padded && masks.len() >= padded);
    // SAFETY: the kernel reads `width` samples of 8 rows, and writes `padded` blocks and masks.
    unsafe {
        highway_jpeg_transform(
            samples.as_ptr(),
            stride,
            count,
            halve,
            steps,
            out.as_mut_ptr(),
            masks.as_mut_ptr(),
        );
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;

    #[test]
    fn ffi_bounds_transform_exhaustive_and_overflow() {
        let steps = Steps {
            reciprocals: [0; 64],
            corrections: [0; 64],
        };
        let samples = [0; 8 * 64];
        let mut out = [[0; 64]; 4];
        let mut masks = [0; 4];
        for count in [0, 1, 2, 3, 4, usize::MAX / 8, usize::MAX - 1, usize::MAX] {
            for halve in [false, true] {
                for stride in [0, 8, 16, 32, 64, usize::MAX] {
                    for samples_len in [0, 8 * 16 - 1, 8 * 16, 8 * 32, 8 * 64] {
                        for (out_len, masks_len) in [(0, 0), (1, 2), (2, 1), (2, 2), (4, 4)] {
                            let result = catch_unwind(AssertUnwindSafe(|| {
                                transform(
                                    &samples[..samples_len],
                                    stride,
                                    count,
                                    halve,
                                    &steps,
                                    &mut out[..out_len],
                                    &mut masks[..masks_len],
                                );
                            }));
                            let padded = (count as u128).next_multiple_of(BLOCK_STEP as u128);
                            let width = padded * if halve { 16 } else { 8 };
                            let valid = width <= stride as u128
                                && stride as u128 * 8 <= samples_len as u128
                                && padded <= out_len.min(masks_len) as u128;
                            assert_eq!(
                                result.is_ok(),
                                valid,
                                "{count} blocks, halve: {halve}, stride {stride}, \
                                 {samples_len} samples, room for {out_len} and {masks_len}"
                            );
                        }
                    }
                }
            }
        }
    }
}
