"""Tests of the codec steps against T.81 and Pillow (CLAUDE.md §8)."""

import io
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import codec

CFG = yaml.safe_load(Path("config.yaml").read_text())
RNG = np.random.default_rng(0)


def pillow_jpeg(rgb: np.ndarray, q: int) -> bytes:
    """Baseline JPEG from Pillow: 4:2:0, standard Huffman tables."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=q, subsampling=2, optimize=False)
    return buf.getvalue()


def test_dct_round_trip_exact():
    blocks = RNG.uniform(-128, 127, size=(4, 5, 8, 8))
    assert np.max(np.abs(codec.idct(codec.fdct(blocks)) - blocks)) < 1e-9


def test_color_round_trip_within_one_level():
    rgb = RNG.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    back = np.clip(np.round(codec.ycbcr_to_rgb(codec.rgb_to_ycbcr(rgb))), 0, 255)
    assert np.max(np.abs(back - rgb.astype(np.float64))) <= 1


def test_q50_is_annex_k():
    luma, chroma = codec.qtables("standard", 50, CFG)
    np.testing.assert_array_equal(luma, codec.K1_LUMA)
    np.testing.assert_array_equal(chroma, codec.K2_CHROMA)


@pytest.mark.parametrize("q", [1, 5, 10, 25, 30, 50, 75, 90, 95, 100])
def test_scaled_tables_match_pillow(q):
    rgb = RNG.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    pil = Image.open(io.BytesIO(pillow_jpeg(rgb, q))).quantization  # natural order
    luma, chroma = codec.qtables("standard", q, CFG)
    np.testing.assert_array_equal(luma.ravel(), pil[0])
    np.testing.assert_array_equal(chroma.ravel(), pil[1])


def test_huffman_tables_match_pillow():
    rgb = RNG.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    dht = codec.jpeg_huffman_tables(pillow_jpeg(rgb, 75))
    assert dht[(0, 0)] == codec.K3_DC_LUMA
    assert dht[(0, 1)] == codec.K4_DC_CHROMA
    assert dht[(1, 0)] == codec.K5_AC_LUMA
    assert dht[(1, 1)] == codec.K6_AC_CHROMA


def test_zigzag_matches_figure_a6():
    # Independent construction: walk anti-diagonals s = u + v, u rising on odd s.
    cells = sorted(
        ((u, v) for u in range(8) for v in range(8)),
        key=lambda c: (c[0] + c[1], c[0] if (c[0] + c[1]) % 2 else -c[0]),
    )
    np.testing.assert_array_equal(codec.ZIGZAG, [u * 8 + v for u, v in cells])
    # Spot checks read from Figure A.6.
    assert list(codec.ZIGZAG[:6]) == [0, 1, 8, 16, 9, 2]
    assert codec.ZIGZAG[63] == 63 and codec.ZIGZAG[35] == 56


def block_bits(block: np.ndarray, kind: str) -> int:
    return codec.component_bits(block[None].astype(np.int64), kind)


def test_bit_count_dc_only():
    block = np.zeros((8, 8))
    block[0, 0] = 5  # DC diff 5 -> SSSS 3: code '100' (3) + 3 bits; EOB '1010' (4)
    assert block_bits(block, "luma") == 3 + 3 + 4
    # Chroma, DC 0: SSSS 0 code '00' (2), EOB '00' (2)
    assert block_bits(np.zeros((8, 8)), "chroma") == 2 + 2


def test_bit_count_one_ac():
    block = np.zeros((8, 8))
    block[0, 0] = 5
    block[0, 1] = -3  # zigzag 1, run 0, SSSS 2: code 0/2 '01' (2) + 2 bits
    assert block_bits(block, "luma") == (3 + 3) + (2 + 2) + 4


def test_bit_count_zrl():
    block = np.zeros((8, 8))
    block.flat[codec.ZIGZAG[20]] = 1  # run 19 = ZRL (11) + 3/1 '111010' (6) + 1 bit
    assert block_bits(block, "luma") == 2 + 11 + 6 + 1 + 4


def test_bit_count_no_eob_when_last_coefficient_set():
    block = np.zeros((8, 8))
    block[7, 7] = 1  # zigzag 63, run 62 = 3 ZRL + 14/1 symbol, no EOB
    zrl, sym = codec.AC_LEN["luma"][0xF0], codec.AC_LEN["luma"][0xE1]
    assert block_bits(block, "luma") == 2 + 3 * zrl + sym + 1


def test_dc_prediction_uses_mcu_order():
    y = np.zeros((2, 2, 8, 8), dtype=np.int64)
    y[:, :, 0, 0] = [[1, 2], [3, 4]]  # MCU order: 1, 2, 3, 4
    np.testing.assert_array_equal(codec.mcu_order(y)[:, 0, 0], [1, 2, 3, 4])


def test_flat_gray_decodes_exactly():
    rgb = np.full((37, 53, 3), 100, dtype=np.uint8)  # odd size exercises padding
    dec, _ = codec.compress(rgb, "standard", 95, CFG)
    np.testing.assert_array_equal(dec, rgb)


def test_bit_count_close_to_pillow():
    yy, xx = np.mgrid[0:64, 0:96]
    rgb = np.stack([xx * 2, yy * 3, (xx + yy)], axis=-1).clip(0, 255).astype(np.uint8)
    data = pillow_jpeg(rgb, 75)
    pil_bits = (len(data) - codec.jpeg_header_bytes(data)) * 8
    _, bits = codec.compress(rgb, "standard", 75, CFG)
    assert abs(bits - pil_bits) / pil_bits < 0.05


@pytest.mark.parametrize("name", ["uniform", "ramp", "lowpass"])
def test_designs_scale_and_decode(name):
    luma, chroma = codec.base_tables(name, CFG)
    assert luma.shape == chroma.shape == (8, 8)
    rgb = RNG.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
    dec, bits = codec.compress(rgb, name, 50, CFG)
    assert dec.shape == rgb.shape and dec.dtype == np.uint8 and bits > 0
