<div align="center">
    <h1>Kodak Quantization</h1>
    <p><em>Comparing quantization table designs for DCT-based JPEG compression on rate–distortion curves over the Kodak dataset</em></p>
    <p>
        <img src="https://img.shields.io/badge/Python-3.13%2B-3776AB" alt="Python 3.13+"/>
        <img src="https://img.shields.io/badge/NumPy-2.5-013243" alt="NumPy 2.5"/>
        <img src="https://img.shields.io/badge/SciPy-1.18-8CAAE6" alt="SciPy 1.18"/>
        <img src="https://img.shields.io/badge/scikit--image-0.26-F7931E" alt="scikit-image 0.26"/>
        <img src="https://img.shields.io/badge/Pillow-13.0-306998" alt="Pillow 13.0"/>
        <img src="https://img.shields.io/badge/Matplotlib-3.11-11557C" alt="Matplotlib 3.11"/>
    </p>
    <img src="figures/fig3_rd_curves.png" width="1000" alt="Rate–distortion curves (bpp vs PSNR and SSIM) of every quantization table design"/>
</div>

---

## Overview

This repository holds the code for the IF4073 Digital Image Processing (Pemrosesan Citra Digital, ITB) paper *"Comparative Analysis of Quantization Table Designs for DCT-Based JPEG Compression on the Kodak Dataset."*

In JPEG, quantization is the step where information is lost: each of the 64 DCT coefficients of an 8×8 block is divided by a step from a quantization table and rounded. The standard tables (T.81 Annex K) were designed from visibility experiments, but they are only one possible design. This project asks how much the **shape** of the table matters when every design is compared at the **same bit rate**.

The codec is a simple baseline JPEG pipeline written from scratch. All table designs run through exactly the same codec; only the quantization table changes. Each design is scaled over quality factors `Q` and compared on its own rate–distortion curve.

On 24 Kodak images at 1.0 bpp, **`uniform` and `ramp` reach +0.59 dB and +0.51 dB PSNR over the standard tables**, while the standard tables keep the highest SSIM at 0.5 bpp. Dropping high frequencies entirely (`lowpass`) is clearly worse on both metrics.

---

## Method

Each RGB image goes through seven steps (`codec.py`):

1. **Color**: RGB → YCbCr, JFIF full range (ITU-T T.871).
2. **Chroma subsampling 4:2:0**: mean of each 2×2 block of Cb and Cr, after edge-padding the image to a multiple of 16.
3. **Blocks**: split each channel into 8×8 blocks and subtract 128.
4. **2D DCT**: orthonormal DCT-II per block (`scipy.fft.dctn`), equal to the T.81 FDCT.
5. **Quantization**: `Fq = round(F / Qtab)`, where `Qtab` is the design's base table scaled by `Q` with the IJG/libjpeg formula (the one Pillow uses).
6. **Bit count**: zigzag scan, DC difference coding and AC (run, size) symbols, counted with the standard Huffman tables of T.81 Annex K. No file is written and headers are not counted.
7. **Decode**: dequantize, inverse DCT, upsample chroma by pixel repetition, YCbCr → RGB.

Four table designs are compared (`u, v` = vertical/horizontal frequency, 0…7):

| Design | Luma / chroma base table | Idea |
| --- | --- | --- |
| `standard` | T.81 Tables K.1 / K.2 | perceptual tables of the standard (baseline) |
| `uniform` | every entry = 16 | every frequency treated equally |
| `ramp` | `8 + 112 · (u + v) / 14` | step grows linearly with frequency |
| `lowpass` | K.1 / K.2 where `u + v < 4`, other coefficients set to 0 | drop high frequencies entirely |

<div align="center">
    <img src="figures/fig1_tables.png" width="1000" alt="Luma quantization tables of the four designs at Q = 50"/>
</div>

Designs are compared **at equal bpp, not at equal `Q`**: for each image, PSNR and SSIM are interpolated linearly at 0.5, 1.0, 1.5 and 2.0 bpp, then averaged. Each design is tested against `standard` with a paired Wilcoxon signed-rank test over the images. A target bpp that fewer than 20 images reach is reported as *out of range* (no extrapolation).

---

## Results

Mean over the 24 Kodak images, from `results/at_bpp_summary.csv`. The difference from `standard` is in brackets; `*` marks a Wilcoxon p < 0.05.

**PSNR (dB)**

| Design | 0.5 bpp | 1.0 bpp | 1.5 bpp | 2.0 bpp |
| --- | --- | --- | --- | --- |
| `standard` | 29.36 | 32.81 | 34.96 | 36.63 |
| `uniform` | 29.30 (−0.07) | 33.40 (+0.59\*) | 35.99 (+1.04\*) | **37.86 (+1.23\*)** |
| `ramp` | **29.71 (+0.35\*)** | 33.31 (+0.51\*) | 35.72 (+0.77\*) | 37.22 (+0.90\*), n = 22 |
| `lowpass` | 27.56 (−1.81\*) | 27.98 (−4.83\*) | out of range (n = 10) | out of range (n = 1) |

**SSIM**

| Design | 0.5 bpp | 1.0 bpp | 1.5 bpp | 2.0 bpp |
| --- | --- | --- | --- | --- |
| `standard` | **0.8174** | **0.8995** | 0.9313 | 0.9493 |
| `uniform` | 0.7986 (−0.0188\*) | 0.8953 (−0.0042) | **0.9356 (+0.0043\*)** | **0.9561 (+0.0068\*)** |
| `ramp` | 0.8138 (−0.0036\*) | 0.8979 (−0.0015\*) | 0.9332 (+0.0019\*) | 0.9510 (+0.0033\*), n = 22 |
| `lowpass` | 0.7865 (−0.0309\*) | 0.8095 (−0.0899\*) | out of range (n = 10) | out of range (n = 1) |

- **PSNR and SSIM disagree at low rates.** At 0.5 bpp `ramp` has the highest PSNR, but `standard` has the highest SSIM. From 1.5 bpp up, both metrics favor `uniform`.
- **`lowpass` saturates.** Its PSNR stays near 28 dB whatever the `Q`, and its curve ends near 1.5 bpp.
- **Codec check:** with the standard tables our codec stays within 0.2–1.5 % of Pillow's entropy-coded size and 0.11–0.53 dB of its PSNR (`results/pillow_summary.csv`). The remaining gap comes from byte stuffing in Pillow's file, libjpeg's integer DCT and its chroma upsampling.

<div align="center">
    <img src="figures/fig4_diff_vs_standard.png" width="1000" alt="PSNR and SSIM difference from the standard tables at each target bpp"/>
</div>

Artifact crops of the smoothest (kodim23) and most textured (kodim13) image, at `Q = 10` and at 0.5 bpp:

<div align="center">
    <img src="figures/fig5_artifacts.png" width="1000" alt="Artifact crops per design for a smooth and a textured image"/>
</div>

All figures are in `figures/` (PNG, 300 dpi):

| Figure | Content |
| --- | --- |
| `fig1_tables.png` | Luma quantization tables of every design at `Q = 50` |
| `fig2_block.png` | One 8×8 block: pixels, DCT coefficients, quantized coefficients per design |
| `fig3_rd_curves.png` | Rate–distortion curves, bpp vs PSNR and SSIM (Pillow dashed) |
| `fig4_diff_vs_standard.png` | PSNR and SSIM difference from `standard` at each target bpp |
| `fig5_artifacts.png` | Artifact crops per design, smooth vs textured image |

---

## Project Structure

```
.
├── codec.py              # pipeline steps, table designs, Q scaling, Annex K bit count
├── metrics.py            # MSE, PSNR, SSIM, bpp, compression ratio
├── experiment.py         # table comparison, artifact samples, Pillow validation → results/
├── figures.py            # paper figures → figures/
├── test_codec.py         # unit tests against T.81 and Pillow
├── config.yaml           # all parameters
├── pyproject.toml        # pinned dependencies, ruff and pytest config
├── uv.lock
├── data/kodak/           # dataset (not in git)
├── results/              # runs.csv, at_bpp*.csv, pillow*.csv, tables.md, decoded/
└── figures/              # fig1–fig5 (PNG, 300 dpi)
```

---

## Dependencies

Python 3.13 or newer and [uv](https://docs.astral.sh/uv/). Packages are pinned in `pyproject.toml` and `uv.lock`: NumPy, SciPy, Pillow, scikit-image, pandas, Matplotlib, PyYAML, plus pytest and ruff for development.

---

## Dataset

The project uses the [Kodak Lossless True Color Image Suite](https://r0k.us/graphics/kodak/): 24 PNG images, 24-bit RGB, 768×512 (some are portrait, 512×768). The images are credited to Eastman Kodak and released for unrestricted use. They are not included in this repository.

All 24 images are used, with no resizing or cropping.

---

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/adndax/kodak-quantization.git
cd kodak-quantization
```

### 2. Download the dataset

```bash
mkdir -p data/kodak
for i in $(seq -w 1 24); do
  curl -sSo data/kodak/kodim$i.png https://r0k.us/graphics/kodak/kodak/kodim$i.png
done
```

### 3. Reproduce the experiment

```bash
uv sync                          # create .venv and install pinned packages
uv run pytest -q                 # unit tests
uv run python experiment.py      # about 3 minutes → results/
uv run python figures.py         # → figures/
```

The pipeline has no randomness, so rerunning `experiment.py` gives the same numbers every time.

---

## Implementation Notes

- Quality scaling follows libjpeg exactly, including the integer division `S = 5000 // Q` (for example `Q = 30` gives `S = 166`). The scaled tables equal the ones Pillow writes; this is tested.
- DC prediction runs over the luma blocks in 4:2:0 MCU order, as in an interleaved baseline scan.
- Huffman tables K.3–K.6 are copied from T.81 Annex K and checked against the DHT segments Pillow writes.
- Pillow is used only to validate the codec, never to encode the compared designs.

---

## Author

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/adndax">
        <img src="https://avatars.githubusercontent.com/adndax" width="100" style="border-radius: 50%;" /><br />
        <span><b>Adinda Putri</b></span><br/>
        <p>13523071</p>
      </a>
    </td>
  </tr>
</table>
