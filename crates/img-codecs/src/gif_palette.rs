//! Palettes for GIF, which are the same as those of the `gif` crate: all colors if there are few,
//! and otherwise what the `NeuQuant` algorithm by Anthony Dekker (1994) makes of them.

use img_highway::gif::{NEURONS, Network, REACH, learn};

pub struct Indexed {
    /// Three bytes to a color.
    pub palette: Vec<u8>,
    pub indices: Vec<u8>,
    pub transparent: Option<u8>,
}

type Color = [u8; 4];

/// Where in a table of `1 << BITS` entries to look for a color.
#[inline(always)]
fn slot<const BITS: u32>(color: Color) -> usize {
    (u32::from_le_bytes(color).wrapping_mul(0x9E37_79B1) >> (32 - BITS)) as usize
}

/// Learns from one in `speed` pixels, if there are too many colors for all of them to fit.
pub fn index(rgba: &[Color], speed: usize) -> Indexed {
    // All transparent pixels get the color of the first one.
    let clear = rgba.iter().find(|pixel| pixel[3] == 0).copied();
    let pixels: Vec<Color> = rgba
        .iter()
        .map(|&pixel| match (pixel, clear) {
            ([_, _, _, 0], Some(clear)) => clear,
            ([r, g, b, _], _) => [r, g, b, 255],
        })
        .collect();
    index_exactly(&pixels, clear).unwrap_or_else(|| index_learned(&pixels, speed, clear))
}

fn index_exactly(pixels: &[Color], clear: Option<Color>) -> Option<Indexed> {
    const BITS: u32 = 10;
    const EMPTY: u16 = u16::MAX;
    let mut slots = [EMPTY; 1 << BITS];
    let mut found: Vec<Color> = Vec::with_capacity(256);
    let mut indices = Vec::with_capacity(pixels.len());
    let mut last = None;
    for &pixel in pixels {
        let number = match last {
            Some((color, number)) if color == pixel => number,
            _ => {
                let mut at = slot::<BITS>(pixel);
                while slots[at] != EMPTY && found[usize::from(slots[at])] != pixel {
                    at = (at + 1) % slots.len();
                }
                if slots[at] == EMPTY {
                    if found.len() == 256 {
                        return None;
                    }
                    slots[at] = found.len() as u16;
                    found.push(pixel);
                }
                slots[at] as u8
            }
        };
        last = Some((pixel, number));
        indices.push(number);
    }

    let mut sorted = found.clone();
    sorted.sort_unstable();
    let place = |color: &Color| sorted.binary_search(color).map_or(0, |at| at as u8);
    let mut places = [0; 256];
    for (to, color) in places.iter_mut().zip(&found) {
        *to = place(color);
    }
    for index in &mut indices {
        *index = places[usize::from(*index)];
    }
    Some(Indexed {
        palette: sorted.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect(),
        indices,
        transparent: clear.as_ref().map(place),
    })
}

fn index_learned(pixels: &[Color], speed: usize, clear: Option<Color>) -> Indexed {
    const BITS: u32 = 12;
    let palette = Palette::new(&network_for(pixels, speed));
    // The colors last looked up. No pixel is this nearly transparent.
    let mut known = vec![([0, 0, 0, 1], 0); 1 << BITS];
    let indices = pixels
        .iter()
        .map(|&pixel| {
            let entry = &mut known[slot::<BITS>(pixel)];
            if entry.0 != pixel {
                *entry = (pixel, palette.nearest(pixel));
            }
            entry.1
        })
        .collect();
    Indexed {
        palette: palette
            .colors
            .iter()
            .flat_map(|c| [c[0], c[1], c[2]])
            .map(|v| v as u8)
            .collect(),
        indices,
        transparent: clear.map(|color| palette.nearest(color)),
    }
}

/// How much less neighbors of the winner get pulled the farther away they are.
fn falloff(rate: f64, radius: usize) -> [f64; 2 * REACH + 1] {
    let mut out = [0.0; 2 * REACH + 1];
    let square = (radius * radius) as f64;
    for distance in 0..radius {
        let less = rate * (square - (distance * distance) as f64) / square;
        out[REACH + 1 + distance] = less;
        out[REACH - 1 - distance] = less;
    }
    out
}

fn network_for(pixels: &[Color], speed: usize) -> Network {
    const RATE_ONE: i32 = 1024;
    const RADIUS_SHIFT: i32 = 6;
    let even = std::array::from_fn(|i| i as f64);
    let alpha = std::array::from_fn(|i| if i < 16 { i as f64 * 16.0 } else { 255.0 });
    let mut network = Network {
        colors: [even, even, even, alpha],
        bias: [0.0; NEURONS],
        frequency: [1.0 / NEURONS as f64; NEURONS],
    };

    let samples = pixels.len() / speed;
    let samples_per_cycle = (samples / (NEURONS / 2)).max(1);
    let step = [499, 491, 478, 503]
        .into_iter()
        .find(|prime| !pixels.len().is_multiple_of(*prime))
        .unwrap_or(503);
    let slowdown = 30 + (speed as i32 - 1) / 3;
    let mut rate = RATE_ONE;
    let mut scaled_radius = (REACH as i32) << RADIUS_SHIFT;
    let mut at = 0;
    let mut done = 0;
    while done < samples {
        let radius = match (scaled_radius >> RADIUS_SHIFT) as usize {
            0 | 1 => 0,
            radius => radius,
        };
        let by = f64::from(rate) / f64::from(RATE_ONE);
        let less = falloff(by, radius);
        for _ in 0..samples_per_cycle.min(samples - done) {
            let color = pixels[at].map(f64::from);
            learn(&mut network, &color, by, &less, radius);
            at = (at + step) % pixels.len();
        }
        done += samples_per_cycle;
        rate -= rate / slowdown;
        scaled_radius -= scaled_radius / 30;
    }
    network
}

struct Palette {
    /// Sorted by green.
    colors: [[i32; 4]; NEURONS],
    /// Where to start looking for each green.
    starts: [usize; 256],
}

impl Palette {
    fn new(network: &Network) -> Self {
        let mut colors: [[i32; 4]; NEURONS] = std::array::from_fn(|i| {
            std::array::from_fn(|channel| (network.colors[channel][i].round() as i32).clamp(0, 255))
        });
        let mut starts = [NEURONS - 1; 256];
        let mut previous = 0;
        let mut from = 0;
        for i in 0..NEURONS {
            // The first of the smallest, as the order of equal ones is that of the crate.
            let smallest = (i..NEURONS).min_by_key(|&k| colors[k][1]).unwrap_or(i);
            colors.swap(i, smallest);
            let green = colors[i][1] as usize;
            if green != previous {
                starts[previous] = usize::midpoint(from, i);
                starts[previous + 1..green].fill(i);
                previous = green;
                from = i;
            }
        }
        starts[previous] = usize::midpoint(from, NEURONS - 1);
        Self { colors, starts }
    }

    /// Looks up and down from where the green is about right, until that alone is too far off.
    fn nearest(&self, color: Color) -> u8 {
        let to = color.map(i32::from);
        let start = self.starts[usize::from(color[1])];
        let mut best = (i32::MAX, 0);
        // Whether it makes sense to go on.
        let mut look = |i: usize| {
            let difference: [i32; 4] = std::array::from_fn(|c| self.colors[i][c] - to[c]);
            let green = difference[1] * difference[1];
            if green >= best.0 {
                return false;
            }
            let distance = difference.iter().map(|v| v * v).sum();
            if distance < best.0 {
                best = (distance, i);
            }
            true
        };
        // The first color is not looked at on the way down, as in the crate.
        let (mut up, mut down) = (start, start.saturating_sub(1));
        while up < NEURONS || down > 0 {
            if up < NEURONS {
                if !look(up) {
                    break;
                }
                up += 1;
            }
            if down > 0 {
                if !look(down) {
                    break;
                }
                down -= 1;
            }
        }
        best.1 as u8
    }
}

#[cfg(test)]
mod tests {
    use gif::Frame;

    use super::*;

    #[test]
    fn palettes_are_the_same_as_those_of_the_crate() {
        let mut state = 1_u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8).to_le_bytes()
        };
        // How many colors, of which only some differ in each channel, and how much is transparent.
        for (mask, clear) in [
            (0xC0, 0),
            (0xE0, 40),
            (0xF0, 0),
            (0xF8, 200),
            (0xFF, 0),
            (0xFF, 128),
        ] {
            for (width, height) in [(1, 1), (20, 13), (64, 64), (499, 3)] {
                let rgba: Vec<Color> = (0..width * height)
                    .map(|i| {
                        let [r, g, _, a] = next().map(|v| v & mask);
                        let [_, _, chance, _] = next();
                        let alpha = if chance < clear { 0 } else { a | 1 };
                        [r, (g / 2 + (i % 100) as u8) & mask, r ^ g, alpha]
                    })
                    .collect();
                for speed in [1, 10, 30] {
                    let mut copy = rgba.as_flattened().to_vec();
                    let size = (width as u16, height as u16);
                    let expected = Frame::from_rgba_speed(size.0, size.1, &mut copy, speed);
                    let actual = index(&rgba, speed as usize);
                    let name = format!("{mask:x} {clear} {width}x{height} {speed}");
                    assert_eq!(Some(actual.palette), expected.palette, "{name}");
                    assert_eq!(actual.indices, *expected.buffer, "{name}");
                    assert_eq!(actual.transparent, expected.transparent, "{name}");
                }
            }
        }
    }
}
