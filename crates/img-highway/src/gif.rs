//! What it takes to learn a palette for a GIF.

pub const NEURONS: usize = 256;

/// How many neurons away one can still get pulled along.
pub const REACH: usize = 32;

/// Colors that settle between those of an image.
#[repr(C)]
pub struct Network {
    /// Red, green, blue and alpha.
    pub colors: [[f64; NEURONS]; 4],
    /// The head start of each neuron.
    pub bias: [f64; NEURONS],
    pub frequency: [f64; NEURONS],
}

unsafe extern "C" {
    fn highway_gif_learn(
        network: &mut Network,
        color: &[f64; 4],
        rate: f64,
        falloff: &[f64; 2 * REACH + 1],
        radius: usize,
    );
}

/// Pulls a neuron near `color` towards it by `rate`, and those less than `radius` away by what
/// `falloff` has for their distance. The one in the middle of `falloff` is zero.
#[inline(always)]
pub fn learn(
    network: &mut Network,
    color: &[f64; 4],
    rate: f64,
    falloff: &[f64; 2 * REACH + 1],
    radius: usize,
) {
    assert!(radius <= REACH);
    // SAFETY: the kernel stays within `network`, and within `radius` of the middle of `falloff`.
    unsafe { highway_gif_learn(network, color, rate, falloff, radius) }
}
