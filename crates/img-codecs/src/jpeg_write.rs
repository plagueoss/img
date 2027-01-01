//! Writes JPEG files, which are the same as those of the `jpeg-encoder` crate where that uses AVX2.
//!
//! The arithmetic is in `img-highway`. What is left are the codes and the order of things.

use img_highway::jpeg::{BLOCK_STEP, PIXEL_STEP, Steps, convert, transform};

const LUMA: [u32; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

const CHROMA: [u32; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// Where the coefficients are in a block, in the order they are written.
const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// The other way around.
const PLACE: [u8; 64] = [
    0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42, 3, 8, 12, 17, 25, 30, 41, 43, 9, 11,
    18, 24, 31, 40, 44, 53, 10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60, 21, 34,
    37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63,
];

/// How many codes there are of each length, and then what they stand for.
const DC_LUMA: [u8; 28] = [
    0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
];

const AC_LUMA: [u8; 178] = [
    0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125, 1, 2, 3, 0, 4, 17, 5, 18, 33, 49, 65, 6, 19,
    81, 97, 7, 34, 113, 20, 50, 129, 145, 161, 8, 35, 66, 177, 193, 21, 82, 209, 240, 36, 51, 98,
    114, 130, 9, 10, 22, 23, 24, 25, 26, 37, 38, 39, 40, 41, 42, 52, 53, 54, 55, 56, 57, 58, 67,
    68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105,
    106, 115, 116, 117, 118, 119, 120, 121, 122, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147,
    148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180,
    181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213,
    214, 215, 216, 217, 218, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 241, 242, 243, 244,
    245, 246, 247, 248, 249, 250,
];

const DC_CHROMA: [u8; 28] = [
    0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
];

const AC_CHROMA: [u8; 178] = [
    0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119, 0, 1, 2, 3, 17, 4, 5, 33, 49, 6, 18, 65, 81,
    7, 97, 113, 19, 34, 50, 129, 8, 20, 66, 145, 161, 177, 193, 9, 35, 51, 82, 240, 21, 98, 114,
    209, 10, 22, 36, 52, 225, 37, 241, 23, 24, 25, 26, 38, 39, 40, 41, 42, 53, 54, 55, 56, 57, 58,
    67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104,
    105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 130, 131, 132, 133, 134, 135, 136, 137, 138,
    146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178,
    179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211,
    212, 213, 214, 215, 216, 217, 218, 226, 227, 228, 229, 230, 231, 232, 233, 234, 242, 243, 244,
    245, 246, 247, 248, 249, 250,
];

/// For each symbol its code, shifted left by 8, and the length of that.
type Codes = [u32; 256];

fn codes(table: &[u8]) -> Codes {
    let mut out = [0; 256];
    let (counts, mut symbols) = table.split_at(16);
    let mut code = 0;
    for (length, &count) in (1..).zip(counts) {
        let (these, rest) = symbols.split_at(usize::from(count));
        for &symbol in these {
            out[usize::from(symbol)] = (code << 8) | length;
            code += 1;
        }
        symbols = rest;
        code <<= 1;
    }
    out
}

/// The quantization table for a quality, and how to divide by it.
fn quantization(base: &[u32; 64], quality: u32) -> ([u8; 64], Steps) {
    let quality = quality.clamp(1, 100);
    let scale = if quality < 50 {
        5000 / quality
    } else {
        200 - quality * 2
    };
    let table = base.map(|v| ((v * scale + 50) / 100).clamp(1, 255) as u8);
    let mut steps = Steps {
        reciprocals: [0; 64],
        corrections: [0; 64],
    };
    for (i, &step) in table.iter().enumerate() {
        // The transform leaves values 8 times too large.
        let by = u16::from(step) * 8;
        let rest = 32768 % by;
        let rounds_up = rest > by / 2;
        // Twice that, as the kernel divides by 65536 and not by 32768.
        steps.reciprocals[i] = (32768 / by + u16::from(rounds_up)) * 2;
        steps.corrections[i] = by / 2 + u16::from(rest != 0 && !rounds_up);
    }
    (table, steps)
}

/// The end of the file, and the bits that are not in it yet.
struct Writer {
    out: Vec<u8>,
    hold: u64,
    free: u32,
}

impl Writer {
    #[inline(always)]
    fn put(&mut self, bits: u32, size: u32) {
        if size <= self.free {
            self.hold = (self.hold << size) | u64::from(bits);
            self.free -= size;
            return;
        }
        let over = size - self.free;
        let full = (self.hold << self.free) | u64::from(bits >> over);
        self.spill(full);
        self.hold = u64::from(bits);
        self.free = 64 - over;
    }

    #[inline(always)]
    fn spill(&mut self, full: u64) {
        const HIGH: u64 = 0x8080_8080_8080_8080;
        if full & HIGH & !full.wrapping_add(0x0101_0101_0101_0101) == 0 {
            self.out.extend_from_slice(&full.to_be_bytes());
        } else {
            self.put_escaped(&full.to_be_bytes());
        }
    }

    /// With a zero after each 0xFF, which would start a marker otherwise.
    #[cold]
    fn put_escaped(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0);
            }
        }
    }

    /// Fills the last byte with ones.
    fn finish(&mut self) {
        let count = 64 - self.free;
        if count > 0 {
            let filled = (self.hold << self.free) | ((1 << self.free) - 1);
            self.put_escaped(&filled.to_be_bytes()[..count.div_ceil(8) as usize]);
        }
        self.hold = 0;
        self.free = 64;
    }

    fn segment(&mut self, marker: u8, body: &[u8]) {
        self.out.extend_from_slice(&[0xFF, marker]);
        self.out
            .extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
        self.out.extend_from_slice(body);
    }

    fn huffman(&mut self, place: u8, table: &[u8]) {
        self.segment(0xC4, &[&[place], table].concat());
    }

    /// `last` is the last coefficient that the scan has.
    fn scan(&mut self, components: &[u8], first: u8, last: u8) {
        let mut body = vec![components.len() as u8];
        for &component in components {
            body.extend([component, if component == 0 { 0 } else { 0x11 }]);
        }
        body.extend([first, last, 0]);
        self.segment(0xDA, &body);
    }

    #[inline(always)]
    fn put_value(&mut self, value: i32, zeros: usize, codes: &Codes) {
        let sign = value >> 31;
        let size = 32 - value.unsigned_abs().leading_zeros();
        let bits = (value + sign) as u32 & ((1 << size) - 1);
        let code = codes[((zeros << 4) | size as usize) & 255];
        self.put(((code >> 8) << size) | bits, size + (code & 255));
    }

    /// The coefficients that `mask` has a bit for, in the order they are written. The part that
    /// is written goes from `start` to `end`.
    #[inline(always)]
    fn put_ac(&mut self, block: &[i16; 64], mask: u64, start: usize, end: usize, codes: &Codes) {
        let mut left = mask;
        let mut next = start;
        while left != 0 {
            let k = left.trailing_zeros() as usize;
            left &= left - 1;
            let mut zeros = k - next;
            while zeros > 15 {
                self.put(codes[0xF0] >> 8, codes[0xF0] & 255);
                zeros -= 16;
            }
            let place = usize::from(ZIGZAG[k & 63] & 63);
            self.put_value(i32::from(block[place]), zeros, codes);
            next = k + 1;
        }
        if next < end {
            self.put(codes[0] >> 8, codes[0] & 255);
        }
    }
}

/// From bits for the places in a block to bits in the order they are written.
#[inline(always)]
fn in_order(mut mask: u64) -> u64 {
    let mut ordered = 0;
    while mask != 0 {
        ordered |= 1 << (PLACE[mask.trailing_zeros() as usize & 63] & 63);
        mask &= mask - 1;
    }
    ordered
}

/// The quantized blocks of a component, for some of the image or all of it.
struct Blocks {
    values: Vec<[i16; 64]>,
    masks: Vec<u64>,
    /// In the image, and with room for the kernel.
    columns: usize,
    stride: usize,
    rows: usize,
}

impl Blocks {
    /// `columns` is what `transform()` gets, of which some at the end may not belong to the image.
    fn new(columns: usize, kept_columns: usize, rows: usize) -> Self {
        let stride = columns.next_multiple_of(BLOCK_STEP);
        Self {
            values: vec![[0; 64]; stride * rows],
            masks: vec![0; stride * rows],
            columns: kept_columns,
            stride,
            rows,
        }
    }

    fn row_mut(&mut self, row: usize) -> (&mut [[i16; 64]], &mut [u64]) {
        let range = row * self.stride..(row + 1) * self.stride;
        (&mut self.values[range.clone()], &mut self.masks[range])
    }

    #[inline(always)]
    fn row(&self, row: usize) -> impl Iterator<Item = (&[i16; 64], u64)> {
        let range = row * self.stride..row * self.stride + self.columns;
        let masks = self.masks[range.clone()].iter().copied();
        self.values[range].iter().zip(masks)
    }

    fn all(&self) -> impl Iterator<Item = (&[i16; 64], u64)> {
        (0..self.rows).flat_map(|row| self.row(row))
    }
}

/// The codes for the first coefficient of a block, and for the others.
struct Tables {
    dc: Codes,
    ac: Codes,
}

/// The samples of a row of units, for each component.
struct Planes {
    y: Vec<u8>,
    chroma: [Vec<u8>; 2],
    /// How many of them are in a line, and how far lines are apart.
    width: usize,
    stride: usize,
}

impl Planes {
    fn fill_line(&mut self, pixels: &[[u8; 4]], line: usize, chroma_line: Option<usize>) {
        let at = |line: usize| line * self.stride..(line + 1) * self.stride;
        let y = &mut self.y[at(line)];
        let repeat = |to: &mut [u8]| {
            let last = to[pixels.len() - 1];
            to[pixels.len()..self.width].fill(last);
        };
        if let Some(line) = chroma_line {
            let [cb, cr] = &mut self.chroma;
            let (cb, cr) = (&mut cb[at(line)], &mut cr[at(line)]);
            convert(pixels, y, Some([cb, cr]));
            repeat(cb);
            repeat(cr);
        } else {
            convert(pixels, y, None);
        }
        repeat(y);
    }
}

/// `rgba` has `width` times `height` pixels, and at least one.
pub fn write(rgba: &[[u8; 4]], width: u16, height: u16, quality: u8, progressive: bool) -> Vec<u8> {
    let (luma_table, luma_steps) = quantization(&LUMA, quality.into());
    let (chroma_table, chroma_steps) = quantization(&CHROMA, quality.into());
    let halve = quality < 90;
    // In blocks, for luma. There is one of each chroma.
    let side = if halve { 2 } else { 1 };
    let mut writer = Writer {
        out: Vec::with_capacity(4096 + rgba.len() / 4),
        hold: 0,
        free: 64,
    };
    write_head(
        &mut writer,
        (width, height),
        if halve { 0x22 } else { 0x11 },
        progressive,
        [&luma_table, &chroma_table],
    );
    let tables = [
        Tables {
            dc: codes(&DC_LUMA),
            ac: codes(&AC_LUMA),
        },
        Tables {
            dc: codes(&DC_CHROMA),
            ac: codes(&AC_CHROMA),
        },
    ];

    let (width, height) = (usize::from(width), usize::from(height));
    let columns = width.div_ceil(8 * side);
    let rows = height.div_ceil(8 * side);
    let line_width = columns * side * 8;
    let stride = line_width.next_multiple_of(BLOCK_STEP * side * 8);
    const { assert!((BLOCK_STEP * 8).is_multiple_of(PIXEL_STEP)) };
    let mut planes = Planes {
        y: vec![0; stride * side * 8],
        chroma: [vec![0; stride * 8], vec![0; stride * 8]],
        width: line_width,
        stride,
    };

    // A progressive file needs all blocks at once, any other those of the current row.
    let kept_rows = if progressive { rows } else { 1 };
    let mut blocks = if progressive {
        let in_image = (width.div_ceil(8), height.div_ceil(8));
        let mut luma = Blocks::new(columns * side, in_image.0, rows * side);
        luma.rows = in_image.1;
        [
            luma,
            Blocks::new(columns, columns, rows),
            Blocks::new(columns, columns, rows),
        ]
    } else {
        writer.scan(&[0, 1, 2], 0, 63);
        [
            Blocks::new(columns * side, columns * side, side),
            Blocks::new(columns, columns, 1),
            Blocks::new(columns, columns, 1),
        ]
    };

    let mut last = [0; 3];
    for row in 0..rows {
        for line in 0..side * 8 {
            let y = (row * side * 8 + line).min(height - 1);
            let pixels = &rgba[y * width..(y + 1) * width];
            let chroma_line = line.is_multiple_of(side).then_some(line / side);
            planes.fill_line(pixels, line, chroma_line);
        }

        let row = row % kept_rows;
        let [luma, chroma @ ..] = &mut blocks;
        for part in 0..side {
            let samples = &planes.y[part * 8 * stride..(part + 1) * 8 * stride];
            let (values, masks) = luma.row_mut(row * side + part);
            let count = columns * side;
            transform(samples, stride, count, false, &luma_steps, values, masks);
        }
        for (blocks, samples) in chroma.iter_mut().zip(&planes.chroma) {
            let (values, masks) = blocks.row_mut(row);
            transform(
                samples,
                stride,
                columns,
                halve,
                &chroma_steps,
                values,
                masks,
            );
        }
        if !progressive {
            write_row(&mut writer, &blocks, side, &tables, &mut last);
        }
    }

    if progressive {
        write_scans(&mut writer, &blocks, &tables);
    } else {
        writer.finish();
    }
    writer.out.extend_from_slice(&[0xFF, 0xD9]);
    writer.out
}

fn write_head(
    writer: &mut Writer,
    (width, height): (u16, u16),
    sampling: u8,
    progressive: bool,
    tables: [&[u8; 64]; 2],
) {
    writer.out.extend_from_slice(&[0xFF, 0xD8]);
    writer.segment(0xE0, b"JFIF\0\x01\x02\0\0\x01\0\x01\0\0");
    let mut frame = vec![8];
    frame.extend(height.to_be_bytes());
    frame.extend(width.to_be_bytes());
    frame.extend([3, 0, sampling, 0, 1, 0x11, 1, 2, 0x11, 1]);
    writer.segment(if progressive { 0xC2 } else { 0xC0 }, &frame);
    for (number, table) in (0..).zip(tables) {
        let mut body = vec![number];
        body.extend(ZIGZAG.iter().map(|&place| table[usize::from(place)]));
        writer.segment(0xDB, &body);
    }
    writer.huffman(0x00, &DC_LUMA);
    writer.huffman(0x10, &AC_LUMA);
    writer.huffman(0x01, &DC_CHROMA);
    writer.huffman(0x11, &AC_CHROMA);
}

fn write_row(
    writer: &mut Writer,
    blocks: &[Blocks; 3],
    side: usize,
    tables: &[Tables; 2],
    last: &mut [i32; 3],
) {
    // Its own copy, as the compiler keeps the bits in registers then.
    let mut local = Writer {
        out: std::mem::take(&mut writer.out),
        ..*writer
    };
    let mut put = |(block, mask): (&[i16; 64], u64), component: usize| {
        let tables = &tables[component.min(1)];
        let dc = i32::from(block[0]);
        local.put_value(dc - last[component], 0, &tables.dc);
        last[component] = dc;
        local.put_ac(block, in_order(mask) & !1, 1, 64, &tables.ac);
    };
    let [luma, cb, cr] = blocks;
    if side == 2 {
        let mut upper = luma.row(0);
        let mut lower = luma.row(1);
        for (cb, cr) in cb.row(0).zip(cr.row(0)) {
            for row in [&mut upper, &mut lower] {
                for block in row.take(2) {
                    put(block, 0);
                }
            }
            put(cb, 1);
            put(cr, 2);
        }
    } else {
        for ((y, cb), cr) in luma.row(0).zip(cb.row(0)).zip(cr.row(0)) {
            put(y, 0);
            put(cb, 1);
            put(cr, 2);
        }
    }
    *writer = local;
}

/// First what blocks are on average, then ever finer detail.
fn write_scans(writer: &mut Writer, blocks: &[Blocks; 3], tables: &[Tables; 2]) {
    for (component, blocks) in (0..).zip(blocks) {
        writer.scan(&[component], 0, 0);
        let mut last = 0;
        for (block, _) in blocks.all() {
            let dc = i32::from(block[0]);
            writer.put_value(dc - last, 0, &tables[usize::from(component.min(1))].dc);
            last = dc;
        }
        writer.finish();
    }
    for (start, end) in [(1_u8, 21_u8), (21, 42), (42, 64)] {
        let part = (u64::MAX >> (64 - end)) & (u64::MAX << start);
        for (component, blocks) in (0..).zip(blocks) {
            writer.scan(&[component], start, end - 1);
            let codes = &tables[usize::from(component.min(1))].ac;
            for (block, mask) in blocks.all() {
                let mask = in_order(mask) & part;
                writer.put_ac(block, mask, start.into(), end.into(), codes);
            }
            writer.finish();
        }
    }
}

#[cfg(test)]
mod tests {
    const SIZES: [(u16, u16); 7] = [
        (1, 1),
        (7, 9),
        (8, 8),
        (16, 16),
        (17, 15),
        (33, 50),
        (100, 41),
    ];

    /// Noise that gets stronger to the right, on top of a gradient.
    fn image(width: u16, height: u16) -> Vec<[u8; 4]> {
        let mut state = 1_u32;
        (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (state >> 8).to_le_bytes();
                let strength = u32::from(x) * 255 / u32::from(width);
                let mix = |noise: u8, base: u16| {
                    ((u32::from(noise) * strength + u32::from(base % 256) * (255 - strength)) / 255)
                        as u8
                };
                [
                    mix(noise[0], x),
                    mix(noise[1], y),
                    mix(noise[2], x + y),
                    noise[0],
                ]
            })
            .collect()
    }

    /// The sums are of files that were the same as those of the `jpeg-encoder` crate with AVX2.
    #[test]
    fn files_are_the_same_on_every_processor() {
        let sums = [1, 50, 80, 89, 90, 100].map(|quality| {
            [false, true].map(|progressive| {
                let mut sum = crc32fast::Hasher::new();
                for (width, height) in SIZES {
                    let pixels = image(width, height);
                    sum.update(&super::write(&pixels, width, height, quality, progressive));
                }
                sum.finalize()
            })
        });
        let expected = [
            [0x1b01_4466, 0xcd06_03a7],
            [0x9099_824d, 0xabc5_3484],
            [0x3434_3674, 0xe41c_6026],
            [0x07ed_95a8, 0xdac8_35c1],
            [0x070f_e69b, 0xf132_6ebc],
            [0xe5f5_d1e7, 0xf2b1_2de9],
        ];
        assert_eq!(sums, expected);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn files_are_the_same_as_those_of_the_crate() {
        use jpeg_encoder::{ColorType, Encoder};

        // Without it, the crate rounds in another way.
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for (width, height) in SIZES {
            let pixels = image(width, height);
            for quality in [1, 30, 50, 80, 89, 90, 95, 100] {
                for progressive in [false, true] {
                    let mut expected = Vec::new();
                    let mut encoder = Encoder::new(&mut expected, quality);
                    encoder.set_progressive(progressive);
                    encoder
                        .encode(pixels.as_flattened(), width, height, ColorType::Rgba)
                        .unwrap();
                    let actual = super::write(&pixels, width, height, quality, progressive);
                    assert!(
                        actual == expected,
                        "{width}x{height} at {quality}, progressive: {progressive}"
                    );
                }
            }
        }
    }
}
