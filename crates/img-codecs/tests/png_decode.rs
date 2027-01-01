//! Every kind of PNG, as the encoder only makes some of them.

use std::io::Write;

use flate2::{Compression, write::ZlibEncoder};
use img_codecs::{CodecRegistry, DecodeOptions};

const WIDTH: usize = 13;
const HEIGHT: usize = 11;

/// Where the pixels of each pass start, and how far apart they are.
const ADAM7: [(usize, usize, usize, usize); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

const GRAY: u8 = 0;
const RGB: u8 = 2;
const INDEXED: u8 = 3;
const GRAY_ALPHA: u8 = 4;
const RGBA: u8 = 6;

#[derive(Debug, Clone, Copy)]
struct Kind {
    color: u8,
    depth: u8,
    /// Whether a `tRNS` chunk makes some of it transparent.
    trns: bool,
    interlaced: bool,
}

impl Kind {
    const fn channels(self) -> usize {
        match self.color {
            RGB => 3,
            GRAY_ALPHA => 2,
            RGBA => 4,
            _ => 1,
        }
    }

    /// What the file has for a pixel.
    fn samples(self, x: usize, y: usize) -> Vec<u16> {
        let max = (1_u32 << self.depth) - 1;
        (0..self.channels())
            .map(|channel| {
                let mixed = (y * WIDTH + x + 1) * (channel * 2 + 7) * 2_657;
                u16::try_from(u32::try_from(mixed).unwrap() & max).unwrap()
            })
            .collect()
    }

    /// The pixel that `tRNS` makes transparent, other than for a palette.
    fn clear(self) -> Vec<u16> {
        self.samples(3, 2)
    }

    fn expected(self, x: usize, y: usize) -> [u8; 4] {
        let samples = self.samples(x, y);
        if self.color == INDEXED {
            let [r, g, b] = palette(samples[0]);
            return [r, g, b, if self.trns { alpha(samples[0]) } else { 255 }];
        }
        let to_u8 = |sample: u16| match self.depth {
            16 => sample.to_be_bytes()[0],
            depth => u8::try_from(sample * (255 / ((1 << depth) - 1))).unwrap(),
        };
        let opaque = if self.trns && samples == self.clear() {
            0
        } else {
            255
        };
        let v: Vec<u8> = samples.iter().copied().map(to_u8).collect();
        match self.color {
            GRAY => [v[0], v[0], v[0], opaque],
            GRAY_ALPHA => [v[0], v[0], v[0], v[1]],
            RGB => [v[0], v[1], v[2], opaque],
            _ => [v[0], v[1], v[2], v[3]],
        }
    }

    fn row(self, pixels: impl Iterator<Item = (usize, usize)>) -> Vec<u8> {
        let mut out = vec![0]; // Not filtered
        let mut free = 0;
        for sample in pixels.flat_map(|(x, y)| self.samples(x, y)) {
            if self.depth == 16 {
                out.extend(sample.to_be_bytes());
                continue;
            }
            if free == 0 {
                out.push(0);
                free = 8;
            }
            free -= self.depth;
            *out.last_mut().unwrap() |= u8::try_from(sample).unwrap() << free;
        }
        out
    }

    fn file(self) -> Vec<u8> {
        let passes: &[_] = if self.interlaced {
            &ADAM7
        } else {
            &[(0, 0, 1, 1)]
        };
        let mut data = ZlibEncoder::new(Vec::new(), Compression::default());
        for &(left, top, across, down) in passes {
            for y in (top..HEIGHT).step_by(down) {
                let row = (left..WIDTH).step_by(across).map(|x| (x, y));
                data.write_all(&self.row(row)).unwrap();
            }
        }

        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut head = Vec::new();
        head.extend(u32::try_from(WIDTH).unwrap().to_be_bytes());
        head.extend(u32::try_from(HEIGHT).unwrap().to_be_bytes());
        head.extend([self.depth, self.color, 0, 0, self.interlaced.into()]);
        chunk(&mut out, *b"IHDR", &head);
        let colors = 0..1_u16 << self.depth.min(8);
        if self.color == INDEXED {
            let body: Vec<u8> = colors.clone().flat_map(palette).collect();
            chunk(&mut out, *b"PLTE", &body);
        }
        if self.trns {
            let body: Vec<u8> = if self.color == INDEXED {
                colors.map(alpha).collect()
            } else {
                self.clear()
                    .into_iter()
                    .flat_map(u16::to_be_bytes)
                    .collect()
            };
            chunk(&mut out, *b"tRNS", &body);
        }
        chunk(&mut out, *b"IDAT", &data.finish().unwrap());
        chunk(&mut out, *b"IEND", &[]);
        out
    }
}

fn palette(index: u16) -> [u8; 3] {
    let index = index.to_le_bytes()[0];
    [index, 255 - index, index.wrapping_mul(7)]
}

fn alpha(index: u16) -> u8 {
    index.to_le_bytes()[0].wrapping_mul(31)
}

fn chunk(out: &mut Vec<u8>, name: [u8; 4], body: &[u8]) {
    out.extend(u32::try_from(body.len()).unwrap().to_be_bytes());
    let body = [&name[..], body].concat();
    out.extend(&body);
    out.extend(crc32fast::hash(&body).to_be_bytes());
}

#[test]
fn every_kind_of_png_has_the_right_pixels() {
    let registry = CodecRegistry::new();
    let options = DecodeOptions::default();
    for (color, depths) in [
        (GRAY, &[1, 2, 4, 8, 16][..]),
        (RGB, &[8, 16]),
        (INDEXED, &[1, 2, 4, 8]),
        (GRAY_ALPHA, &[8, 16]),
        (RGBA, &[8, 16]),
    ] {
        for &depth in depths {
            for trns in [false, true] {
                let with_alpha = matches!(color, GRAY_ALPHA | RGBA);
                if trns && with_alpha {
                    continue;
                }
                for interlaced in [false, true] {
                    let kind = Kind {
                        color,
                        depth,
                        trns,
                        interlaced,
                    };
                    let file = kind.file();
                    let image = registry.decode(&file, None, &options).unwrap();
                    assert_eq!(image.has_alpha, trns || with_alpha, "{kind:?}");
                    let pixels = image.rgba.as_chunks::<4>().0;
                    assert_eq!(pixels.len(), WIDTH * HEIGHT, "{kind:?}");
                    for (at, &pixel) in pixels.iter().enumerate() {
                        let (x, y) = (at % WIDTH, at / WIDTH);
                        assert_eq!(pixel, kind.expected(x, y), "{kind:?} at {x}, {y}");
                    }

                    // The end of the image data is missing.
                    let cut = &file[..file.len() - 12 - 4 - 8];
                    assert!(registry.decode(cut, None, &options).is_err(), "{kind:?}");
                }
            }
        }
    }
}
