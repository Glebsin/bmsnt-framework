//! Text: 5x7 bitmap font -> triangles. Temporary until the glyph atlas.

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vertex {
    pub x: f32,
    pub y: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

/// Upper bound for text+UI vertices (the shared buffer is exactly this size).
pub const MAX_VERTS: usize = 65536;

const FONT: [(&str, [u8; 7]); 52] = [
    (
        "0",
        [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
    ),
    (
        "1",
        [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
    ),
    (
        "2",
        [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
    ),
    (
        "3",
        [
            0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110,
        ],
    ),
    (
        "4",
        [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
    ),
    (
        "5",
        [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
    ),
    (
        "6",
        [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        "7",
        [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
    ),
    (
        "8",
        [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        "9",
        [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
    ),
    (
        "A",
        [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        "B",
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
    ),
    (
        "C",
        [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
    ),
    (
        "D",
        [
            0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100,
        ],
    ),
    (
        "E",
        [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
    ),
    (
        "F",
        [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
    ),
    (
        "G",
        [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111,
        ],
    ),
    (
        "H",
        [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        "I",
        [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
    ),
    (
        "J",
        [
            0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100,
        ],
    ),
    (
        "K",
        [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
    ),
    (
        "L",
        [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
    ),
    (
        "M",
        [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        "N",
        [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
    ),
    (
        "O",
        [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        "P",
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
    ),
    (
        "Q",
        [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
    ),
    (
        "R",
        [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
    ),
    (
        "S",
        [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
    ),
    (
        "T",
        [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
    ),
    (
        "U",
        [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
    ),
    (
        "V",
        [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
    ),
    (
        "W",
        [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
    ),
    (
        "X",
        [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
    ),
    (
        "Y",
        [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
    ),
    (
        "Z",
        [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
    ),
    (
        ".",
        [
            0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100,
        ],
    ),
    (
        ":",
        [
            0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000,
        ],
    ),
    (
        "/",
        [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
    ),
    (
        "%",
        [
            0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011,
        ],
    ),
    (
        "!",
        [
            0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100,
        ],
    ),
    (
        "-",
        [
            0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000,
        ],
    ),
    (
        ",",
        [
            0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b00100, 0b01000,
        ],
    ),
    (
        "+",
        [
            0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000,
        ],
    ),
    (
        "=",
        [
            0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000,
        ],
    ),
    (
        "[",
        [
            0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110,
        ],
    ),
    (
        "]",
        [
            0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110,
        ],
    ),
    (
        ";",
        [
            0b00000, 0b00110, 0b00110, 0b00000, 0b00110, 0b00100, 0b01000,
        ],
    ),
    (
        "'",
        [
            0b00110, 0b00110, 0b01000, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
    ),
    (
        "\\",
        [
            0b10000, 0b10000, 0b01000, 0b00100, 0b00010, 0b00001, 0b00001,
        ],
    ),
    (
        "`",
        [
            0b00100, 0b01000, 0b01100, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
    ),
    (
        "\"",
        [
            0b01010, 0b01010, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000,
        ],
    ),
];

fn glyph(ch: char) -> Option<[u8; 7]> {
    // the table is keyed by one-character strings; a stack-encoded char is
    // compared byte for byte, so the lookup allocates nothing per glyph
    let mut key = [0u8; 4];
    let key = ch.encode_utf8(&mut key).as_bytes();
    FONT.iter()
        .find(|(k, _)| k.as_bytes() == key)
        .map(|(_, v)| *v)
}

#[inline]
fn ndc(px: f32, py: f32, w: f32, h: f32) -> (f32, f32) {
    (px / w * 2.0 - 1.0, 1.0 - py / h * 2.0)
}

/// Triangulate text into NDC vertices for a w x h viewport, color (r,g,b).
#[hotpath::measure]
pub fn build_text(
    text: &str,
    x0: f32,
    y0: f32,
    scale: f32,
    w: f32,
    h: f32,
    color: (f32, f32, f32),
) -> Vec<Vertex> {
    // every lit pixel of the 5x7 grid is six vertices, and a glyph lights about
    // fourteen of them: `text.len() * 84` is the typical size, not the worst
    // case, so a dense line may still grow once — reserving the worst case
    // instead cost 2.4 KB per character and grew the frame past the atlas
    let mut out = Vec::with_capacity(text.len() * 84);
    build_text_into(&mut out, text, x0, y0, scale, w, h, color);
    out
}

/// Same glyphs, appended to a caller-owned buffer: the draw path reuses one
/// vertex list per frame instead of allocating a fresh `Vec` per string.
#[hotpath::measure]
#[allow(clippy::too_many_arguments)]
pub fn build_text_into(
    out: &mut Vec<Vertex>,
    text: &str,
    x0: f32,
    y0: f32,
    scale: f32,
    w: f32,
    h: f32,
    color: (f32, f32, f32),
) {
    let (r, g, b) = color;
    let mut cx = x0;

    for ch in text.chars() {
        // the font is uppercase-only
        let ch = ch.to_ascii_uppercase();
        if ch == ' ' {
            cx += 6.0 * scale;
            continue;
        }
        let Some(rows) = glyph(ch) else {
            cx += 6.0 * scale;
            continue;
        };
        for (ry, row) in rows.iter().enumerate() {
            for rx in 0..5 {
                if row & (1 << (4 - rx)) == 0 {
                    continue;
                }
                let px = cx + rx as f32 * scale;
                let py = y0 + ry as f32 * scale;
                let (x1, y1) = ndc(px, py, w, h);
                let (x2, y2) = ndc(px + scale, py, w, h);
                let (x3, y3) = ndc(px + scale, py + scale, w, h);
                let (x4, y4) = ndc(px, py + scale, w, h);
                out.push(Vertex {
                    x: x1,
                    y: y1,
                    r,
                    g,
                    b,
                });
                out.push(Vertex {
                    x: x2,
                    y: y2,
                    r,
                    g,
                    b,
                });
                out.push(Vertex {
                    x: x3,
                    y: y3,
                    r,
                    g,
                    b,
                });
                out.push(Vertex {
                    x: x1,
                    y: y1,
                    r,
                    g,
                    b,
                });
                out.push(Vertex {
                    x: x3,
                    y: y3,
                    r,
                    g,
                    b,
                });
                out.push(Vertex {
                    x: x4,
                    y: y4,
                    r,
                    g,
                    b,
                });
            }
        }
        cx += 6.0 * scale;
    }
}

/// Push a solid-color axis-aligned rectangle (two triangles), px coords
/// against a w x h viewport.
#[allow(clippy::too_many_arguments)]
pub fn push_rect(
    out: &mut Vec<Vertex>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    vw: f32,
    vh: f32,
    color: (f32, f32, f32),
) {
    let (r, g, b) = color;
    let (x1, y1) = ndc(x, y, vw, vh);
    let (x2, y2) = ndc(x + w, y, vw, vh);
    let (x3, y3) = ndc(x + w, y + h, vw, vh);
    let (x4, y4) = ndc(x, y + h, vw, vh);
    out.push(Vertex {
        x: x1,
        y: y1,
        r,
        g,
        b,
    });
    out.push(Vertex {
        x: x2,
        y: y2,
        r,
        g,
        b,
    });
    out.push(Vertex {
        x: x3,
        y: y3,
        r,
        g,
        b,
    });
    out.push(Vertex {
        x: x1,
        y: y1,
        r,
        g,
        b,
    });
    out.push(Vertex {
        x: x3,
        y: y3,
        r,
        g,
        b,
    });
    out.push(Vertex {
        x: x4,
        y: y4,
        r,
        g,
        b,
    });
}

#[cfg(test)]
#[path = "text_tests.rs"]
mod text_tests;
