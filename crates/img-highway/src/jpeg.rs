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
    let padded = count.next_multiple_of(BLOCK_STEP);
    let width = padded * if halve { 16 } else { 8 };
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
