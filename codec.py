"""Baseline JPEG-style codec (T.81) with swappable quantization table designs.

RGB -> YCbCr -> 4:2:0 -> 8x8 DCT -> quantization -> bit count (Annex K Huffman)
-> dequantization -> IDCT -> RGB. No bitstream is written; bits are counted.
"""

from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn, idctn

BLOCK = 8
MCU = 16  # 4:2:0 MCU size in luma pixels

# --- Standard constants (ITU-T T.81, Annex K) ---------------------------------

# Table K.1: luminance quantization table (natural order, row = vertical freq u).
K1_LUMA = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)

# Table K.2: chrominance quantization table.
K2_CHROMA = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.float64,
)

# Figure A.6: zigzag sequence, as natural (row-major) indices of the 8x8 block.
ZIGZAG = np.array(
    [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ]
)  # fmt: skip

# Tables K.3-K.6 as (BITS, HUFFVAL): BITS[i] = number of codes of length i + 1.
K3_DC_LUMA = ([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], list(range(12)))
K4_DC_CHROMA = ([0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], list(range(12)))
K5_AC_LUMA = (
    [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D],
    [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51,
        0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1,
        0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18,
        0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
        0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57,
        0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
        0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92,
        0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
        0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
        0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8,
        0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2,
        0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
    ],
)  # fmt: skip
K6_AC_CHROMA = (
    [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
    [
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07,
        0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09,
        0x23, 0x33, 0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25,
        0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
        0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
        0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74,
        0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
        0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA,
        0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6,
        0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2,
        0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
    ],
)  # fmt: skip

EOB, ZRL = 0x00, 0xF0
MAX_DC_SIZE, MAX_AC_SIZE = 11, 10  # baseline limits for 8-bit samples (Tables F.1, F.2)


def code_lengths(table: tuple[list[int], list[int]]) -> np.ndarray:
    """Huffman code length per symbol (0..255) from BITS/HUFFVAL; 0 = no code."""
    bits, huffval = table
    lengths = np.zeros(256, dtype=np.int64)
    k = 0
    for length, count in enumerate(bits, start=1):
        for _ in range(count):
            lengths[huffval[k]] = length
            k += 1
    return lengths


DC_LEN = {"luma": code_lengths(K3_DC_LUMA), "chroma": code_lengths(K4_DC_CHROMA)}
AC_LEN = {"luma": code_lengths(K5_AC_LUMA), "chroma": code_lengths(K6_AC_CHROMA)}


# --- Quantization table designs (CLAUDE.md §2) --------------------------------


def base_tables(name: str, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Base (luma, chroma) 8x8 tables of a design, before scaling by Q."""
    u, v = np.indices((BLOCK, BLOCK))
    match name:
        case "standard":
            return K1_LUMA.copy(), K2_CHROMA.copy()
        case "uniform":
            t = np.full((BLOCK, BLOCK), float(cfg["uniform_value"]))
            return t, t.copy()
        case "ramp":
            lo, hi = cfg["ramp_min"], cfg["ramp_max"]
            t = lo + (hi - lo) * (u + v) / (2 * (BLOCK - 1))
            return t, t.copy()
        case "lowpass":
            drop = (u + v) >= cfg["keep_diag"]  # inf step -> coefficient quantized to 0
            return np.where(drop, np.inf, K1_LUMA), np.where(drop, np.inf, K2_CHROMA)
    raise ValueError(f"unknown table design: {name}")


def scale_table(base: np.ndarray, q: int) -> np.ndarray:
    """IJG/libjpeg quality scaling (jpeg_quality_scaling + jpeg_add_quant_table)."""
    if not 1 <= q <= 100:
        raise ValueError(f"Q must be in 1..100, got {q}")
    s = 5000 // q if q < 50 else 200 - 2 * q  # integer division, as in libjpeg
    scaled = np.clip(np.floor((base * s + 50) / 100), 1, 255)
    return np.where(np.isinf(base), np.inf, scaled)


def qtables(name: str, q: int, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Scaled (luma, chroma) quantization tables of a design at quality Q."""
    luma, chroma = base_tables(name, cfg)
    return scale_table(luma, q), scale_table(chroma, q)


# --- Pipeline steps (CLAUDE.md §1) ---------------------------------------------


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """Step 1: RGB -> YCbCr, JFIF full range (T.871)."""
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=-1)


def ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    """Step 7: YCbCr -> RGB (T.871), float, not yet rounded."""
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128, ycc[..., 2] - 128
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.stack([r, g, b], axis=-1)


def pad_to_multiple(img: np.ndarray, m: int = MCU) -> np.ndarray:
    """Step 2: pad H and W to a multiple of m by edge replication."""
    h, w = img.shape[:2]
    pad = [(0, -h % m), (0, -w % m)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, pad, mode="edge")


def subsample(c: np.ndarray) -> np.ndarray:
    """Step 2: 4:2:0 chroma subsampling, mean of each 2x2 block."""
    h, w = c.shape
    return c.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def upsample(c: np.ndarray) -> np.ndarray:
    """Step 7: chroma upsampling x2 by pixel repetition."""
    return np.repeat(np.repeat(c, 2, axis=0), 2, axis=1)


def to_blocks(ch: np.ndarray) -> np.ndarray:
    """Step 3: (H, W) -> (nby, nbx, 8, 8)."""
    h, w = ch.shape
    return ch.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).swapaxes(1, 2)


def from_blocks(blocks: np.ndarray) -> np.ndarray:
    """Step 7: (nby, nbx, 8, 8) -> (H, W)."""
    nby, nbx = blocks.shape[:2]
    return blocks.swapaxes(1, 2).reshape(nby * BLOCK, nbx * BLOCK)


def fdct(blocks: np.ndarray) -> np.ndarray:
    """Step 4: 2D DCT-II per 8x8 block (orthonormal = T.81 FDCT for N = 8)."""
    return dctn(blocks, type=2, norm="ortho", axes=(-2, -1))


def idct(coeffs: np.ndarray) -> np.ndarray:
    """Step 7: 2D inverse DCT per 8x8 block."""
    return idctn(coeffs, type=2, norm="ortho", axes=(-2, -1))


def quantize(coeffs: np.ndarray, qtab: np.ndarray) -> np.ndarray:
    """Step 5: Fq = round(F / Qtab)."""
    return np.round(coeffs / qtab).astype(np.int64)


def dequantize(fq: np.ndarray, qtab: np.ndarray) -> np.ndarray:
    """Step 7: F' = Fq * Qtab (dropped entries, step = inf, reconstruct as 0)."""
    return fq * np.where(np.isinf(qtab), 0.0, qtab)


# --- Encode / decode -----------------------------------------------------------


@dataclass
class Encoded:
    """Quantized coefficients of Y, Cb, Cr (nby, nbx, 8, 8) plus what decoding needs."""

    y: np.ndarray
    cb: np.ndarray
    cr: np.ndarray
    qtab_luma: np.ndarray
    qtab_chroma: np.ndarray
    shape: tuple[int, int]  # original (H, W)


def encode(rgb: np.ndarray, qtab_luma: np.ndarray, qtab_chroma: np.ndarray) -> Encoded:
    """Steps 1-5: uint8 RGB -> quantized DCT coefficients."""
    h, w = rgb.shape[:2]
    ycc = rgb_to_ycbcr(pad_to_multiple(rgb))
    y, cb, cr = ycc[..., 0], subsample(ycc[..., 1]), subsample(ycc[..., 2])

    def code(ch: np.ndarray, qtab: np.ndarray) -> np.ndarray:
        return quantize(fdct(to_blocks(ch) - 128), qtab)

    return Encoded(
        code(y, qtab_luma),
        code(cb, qtab_chroma),
        code(cr, qtab_chroma),
        qtab_luma,
        qtab_chroma,
        (h, w),
    )


def decode(enc: Encoded) -> np.ndarray:
    """Step 7: quantized coefficients -> uint8 RGB (depends only on Fq and Qtab)."""

    def rec(fq: np.ndarray, qtab: np.ndarray) -> np.ndarray:
        return from_blocks(idct(dequantize(fq, qtab)) + 128)

    y = rec(enc.y, enc.qtab_luma)
    cb = upsample(rec(enc.cb, enc.qtab_chroma))
    cr = upsample(rec(enc.cr, enc.qtab_chroma))
    rgb = ycbcr_to_rgb(np.stack([y, cb, cr], axis=-1))
    h, w = enc.shape
    return np.clip(np.round(rgb[:h, :w]), 0, 255).astype(np.uint8)


# --- Entropy coding: bit count (CLAUDE.md §1.6) --------------------------------


def size_category(v: np.ndarray) -> np.ndarray:
    """SSSS category: number of magnitude bits of each integer (Tables F.1/F.2)."""
    a = np.abs(v).astype(np.int64)
    out = np.zeros_like(a)
    nz = a > 0
    out[nz] = np.floor(np.log2(a[nz])).astype(np.int64) + 1
    return out


def mcu_order(blocks: np.ndarray) -> np.ndarray:
    """Luma blocks (nby, nbx, 8, 8) -> (n, 8, 8) in 4:2:0 interleaved MCU order."""
    nby, nbx = blocks.shape[:2]
    b = blocks.reshape(nby // 2, 2, nbx // 2, 2, BLOCK, BLOCK).transpose(0, 2, 1, 3, 4, 5)
    return b.reshape(-1, BLOCK, BLOCK)


def component_bits(blocks: np.ndarray, kind: str) -> int:
    """Huffman bits (code + magnitude) of one component, blocks (n, 8, 8) in scan order."""
    zz = blocks.reshape(len(blocks), BLOCK * BLOCK)[:, ZIGZAG]
    dc_len, ac_len = DC_LEN[kind], AC_LEN[kind]

    # DC: difference from the previous block of the same component (predictor starts at 0).
    diff = np.diff(zz[:, 0], prepend=0)
    dc_size = size_category(diff)
    if dc_size.max(initial=0) > MAX_DC_SIZE:
        raise ValueError("DC difference out of baseline range")
    bits = int(dc_len[dc_size].sum() + dc_size.sum())

    # AC: (run, size) symbols over non-zero coefficients, ZRL for runs > 15, EOB at the end.
    ac = zz[:, 1:]
    rows, cols = np.nonzero(ac)
    vals = ac[rows, cols]
    size = size_category(vals)
    if size.max(initial=0) > MAX_AC_SIZE:
        raise ValueError("AC coefficient out of baseline range")
    prev = np.full_like(cols, -1)  # zigzag position of the previous non-zero AC in the block
    prev[1:] = np.where(rows[1:] == rows[:-1], cols[:-1], -1)
    run = cols - prev - 1
    symbols = ((run % 16) << 4) | size
    bits += int(ac_len[symbols].sum() + size.sum() + (run // 16).sum() * ac_len[ZRL])

    # EOB unless the block's last non-zero coefficient is at zigzag position 63.
    last = np.full(len(ac), -1)
    last[rows] = cols  # rows are sorted, so the last write per block wins
    bits += int((last < ac.shape[1] - 1).sum() * ac_len[EOB])
    return bits


def count_bits(enc: Encoded) -> int:
    """Step 6: total entropy-coded bits with the standard Huffman tables (no headers)."""
    return (
        component_bits(mcu_order(enc.y), "luma")
        + component_bits(enc.cb.reshape(-1, BLOCK, BLOCK), "chroma")
        + component_bits(enc.cr.reshape(-1, BLOCK, BLOCK), "chroma")
    )


def compress(rgb: np.ndarray, name: str, q: int, cfg: dict) -> tuple[np.ndarray, int]:
    """Encode + count bits + decode one image with a table design at quality Q."""
    enc = encode(rgb, *qtables(name, q, cfg))
    return decode(enc), count_bits(enc)


# --- JPEG file inspection (for the Pillow validation only) ---------------------


def jpeg_header_bytes(data: bytes) -> int:
    """Bytes of a baseline JPEG file that are not entropy-coded data (markers + EOI)."""
    i = 2  # SOI
    while i < len(data):
        if data[i] != 0xFF:
            raise ValueError(f"expected marker at byte {i}")
        marker = data[i + 1]
        seg_len = int.from_bytes(data[i + 2 : i + 4], "big")
        i += 2 + seg_len
        if marker == 0xDA:  # SOS: entropy-coded data follows until EOI
            if data[-2:] != b"\xff\xd9":
                raise ValueError("file does not end with EOI")
            return i + 2
    raise ValueError("no SOS marker found")


def jpeg_huffman_tables(data: bytes) -> dict[tuple[int, int], tuple[list[int], list[int]]]:
    """DHT segments of a JPEG file as {(class, id): (BITS, HUFFVAL)}."""
    tables = {}
    i = 2
    while i < len(data) and data[i + 1] != 0xDA:
        seg_len = int.from_bytes(data[i + 2 : i + 4], "big")
        if data[i + 1] == 0xC4:
            j, end = i + 4, i + 2 + seg_len
            while j < end:
                tc, th = data[j] >> 4, data[j] & 0x0F
                bits = list(data[j + 1 : j + 17])
                n = sum(bits)
                tables[(tc, th)] = (bits, list(data[j + 17 : j + 17 + n]))
                j += 17 + n
        i += 2 + seg_len
    return tables
