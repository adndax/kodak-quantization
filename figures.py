"""Paper figures (CLAUDE.md §6) from results/ → figures/ (PNG)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import uniform_filter

import codec
from experiment import BASELINE, load_config

# One fixed color per table design (validated categorical slots, light mode).
COLORS = {"standard": "#257de0", "uniform": "#f47230", "ramp": "#00b894", "lowpass": "#f2a600"}
MARKERS = {"standard": "o", "uniform": "s", "ramp": "^", "lowpass": "D"}
TEXT, GRID = "#191919", "#d9d9d9"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.edgecolor": "#888888",
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def save(fig: plt.Figure, path: Path, dpi: int) -> None:
    """Write one figure and close it."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path}")


def load_rgb(path: Path) -> np.ndarray:
    """uint8 RGB image."""
    return np.asarray(Image.open(path).convert("RGB"))


# --- Fig. 1: table designs -------------------------------------------------------


def fig_tables(cfg: dict, out: Path) -> None:
    """Luma quantization tables of each design at figure_Q as annotated heatmaps."""
    q, names = cfg["figure_Q"], cfg["tables"]
    tabs = {n: codec.qtables(n, q, cfg)[0] for n in names}
    vmax = max(t[np.isfinite(t)].max() for t in tabs.values())
    fig, axes = plt.subplots(1, len(names), figsize=(2.4 * len(names), 2.6), layout="constrained")
    for ax, (name, t) in zip(axes, tabs.items(), strict=True):
        im = ax.imshow(np.where(np.isfinite(t), t, np.nan), cmap="Blues", vmin=0, vmax=vmax)
        for (u, v), val in np.ndenumerate(t):
            label = "∞" if np.isinf(val) else f"{val:.0f}"
            ax.text(v, u, label, ha="center", va="center", fontsize=6,
                    color="white" if np.isfinite(val) and val > 0.55 * vmax else TEXT)  # fmt: skip
        ax.set_title(name)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xlabel("v (horizontal frequency)")
    axes[0].set_ylabel("u (vertical frequency)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="quantization step")
    fig.suptitle(f"Luma quantization tables at Q = {q}")
    save(fig, out / "fig1_tables.png", cfg["dpi"])


# --- Fig. 2: one 8x8 block -------------------------------------------------------


def pick_block(rgb: np.ndarray) -> tuple[int, int]:
    """Luma block whose variance is closest to the 95th percentile (detailed, not extreme)."""
    y = codec.to_blocks(codec.rgb_to_ycbcr(codec.pad_to_multiple(rgb))[..., 0])
    var = y.var(axis=(-2, -1)).ravel()
    target = np.quantile(var, 0.95)
    idx = int(np.argmin(np.abs(var - target)))
    return np.unravel_index(idx, y.shape[:2])


def fig_block(cfg: dict, picks: dict[str, str], out: Path) -> None:
    """Pixels, DCT coefficients and quantized coefficients of one luma block per design."""
    rgb = load_rgb(Path(cfg["data_dir"]) / f"{picks['textured']}.png")
    by, bx = pick_block(rgb)
    y = codec.to_blocks(codec.rgb_to_ycbcr(codec.pad_to_multiple(rgb))[..., 0])[by, bx]
    coeffs = codec.fdct(y - 128)
    q, names = cfg["figure_Q"], cfg["tables"]
    panels = [("pixels (Y)", y, "gray", "{:.0f}"), ("DCT coefficients", coeffs, "RdBu_r", "{:.0f}")]
    for n in names:
        fq = codec.quantize(coeffs, codec.qtables(n, q, cfg)[0])
        panels.append((f"{n}: {np.count_nonzero(fq)} non-zero", fq, "RdBu_r", "{:d}"))

    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 2.6), layout="constrained")
    for ax, (title, data, cmap, fmt) in zip(axes, panels, strict=True):
        if cmap == "gray":
            ax.imshow(data, cmap=cmap, vmin=0, vmax=255)
        else:
            lim = np.abs(data).max() or 1
            ax.imshow(np.sign(data) * np.log1p(np.abs(data)), cmap=cmap,
                      vmin=-np.log1p(lim), vmax=np.log1p(lim))  # fmt: skip
        lim = np.log1p(np.abs(data).max() or 1)
        for (u, v), val in np.ndenumerate(data):
            if cmap == "gray" or val != 0:
                dark = val < 128 if cmap == "gray" else np.log1p(abs(val)) > 0.7 * lim
                ax.text(v, u, fmt.format(val), ha="center", va="center", fontsize=5,
                        color="white" if dark else TEXT)  # fmt: skip
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"One 8×8 luma block of {picks['textured']} (block row {by}, col {bx}), Q = {q}")
    save(fig, out / "fig2_block.png", cfg["dpi"])


# --- Fig. 3: rate-distortion curves ---------------------------------------------


def fig_rd(cfg: dict, res: Path, out: Path) -> None:
    """Mean bpp vs mean PSNR and SSIM per design over Q (Pillow standard dashed)."""
    runs = pd.read_csv(res / "runs_summary.csv")
    pil = pd.read_csv(res / "pillow_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    for ax, metric, label in zip(axes, ("psnr", "ssim"), ("PSNR (dB)", "SSIM"), strict=True):
        for name in cfg["tables"]:
            g = runs[runs["table"] == name].sort_values("bpp_mean")
            ax.plot(g["bpp_mean"], g[f"{metric}_mean"], color=COLORS[name], lw=2,
                    marker=MARKERS[name], ms=4, label=name)  # fmt: skip
        ax.plot(pil["pillow_bpp_mean"], pil[f"pillow_{metric}_mean"], color=COLORS[BASELINE],
                lw=1.2, ls="--", label="standard (Pillow)")  # fmt: skip
        for t in cfg["bpp_targets"]:
            ax.axvline(t, color=GRID, lw=0.8, zorder=0)
        ax.set_xlabel("bits per pixel (bpp)")
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, lw=0.5)
    axes[0].legend(loc="lower right")
    fig.suptitle("Rate–distortion, mean over 24 Kodak images (one point per Q)")
    save(fig, out / "fig3_rd_curves.png", cfg["dpi"])


# --- Fig. 4: differences at equal bpp -------------------------------------------


def fig_diff(cfg: dict, res: Path, out: Path) -> None:
    """ΔPSNR and ΔSSIM vs standard at each target bpp (mean ± std, Wilcoxon p)."""
    s = pd.read_csv(res / "at_bpp_summary.csv")
    others = [n for n in cfg["tables"] if n != BASELINE]
    targets = cfg["bpp_targets"]
    x = np.arange(len(targets))
    width = 0.8 / len(others)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    for ax, metric, label in zip(axes, ("psnr", "ssim"), ("ΔPSNR (dB)", "ΔSSIM"), strict=True):
        for i, name in enumerate(others):
            g = s[s["table"] == name].set_index("bpp").loc[targets]
            pos = x + (i - (len(others) - 1) / 2) * width
            ax.bar(pos, g[f"d{metric}_mean"], width * 0.9, yerr=g[f"d{metric}_std"],
                   color=COLORS[name], label=name, capsize=2,
                   error_kw={"lw": 0.8, "ecolor": TEXT})  # fmt: skip
            for p_, xm, ym, sd in zip(pos, g[f"p_{metric}"], g[f"d{metric}_mean"],
                                      g[f"d{metric}_std"], strict=True):  # fmt: skip
                if np.isnan(ym):  # target bpp out of this design's range
                    ax.text(p_, 0, "n/a", ha="center", va="bottom", fontsize=6, rotation=90)
                elif xm < 0.05:
                    ax.text(p_, ym + np.sign(ym or 1) * sd, "*", ha="center",
                            va="bottom" if ym >= 0 else "top", fontsize=8)  # fmt: skip
        ax.axhline(0, color=TEXT, lw=0.8)
        ax.set_xticks(x, [f"{t:g}" for t in targets])
        ax.set_xlabel("target bpp")
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, lw=0.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=len(others))
    fig.suptitle(
        "Difference vs standard at equal bpp (mean ± std, * Wilcoxon p < 0.05, n/a = out of range)"
    )
    save(fig, out / "fig4_diff_vs_standard.png", cfg["dpi"])


# --- Fig. 5: artifact crops --------------------------------------------------------


def crop_origin(rgb: np.ndarray, size: int, smooth: bool) -> tuple[int, int]:
    """Top-left of the crop: flattest window (smooth image) or strongest edges (textured)."""
    y = codec.rgb_to_ycbcr(rgb)[..., 0]
    gy, gx = np.gradient(y)
    score = uniform_filter(np.hypot(gx, gy), size=size, mode="nearest")
    h, w = y.shape
    half = size // 2
    valid = score[half : h - size + half + 1, half : w - size + half + 1]
    idx = np.argmin(valid) if smooth else np.argmax(valid)
    return np.unravel_index(int(idx), valid.shape)


def fig_artifacts(cfg: dict, res: Path, out: Path) -> None:
    """Zoomed crops per design: smooth (blocking) and textured (ringing/blur) images."""
    art = pd.read_csv(res / "artifacts.csv")
    size, names = cfg["crop_size"], cfg["tables"]
    row_specs = [
        (role, mode) for role in ("smooth", "textured") for mode in ("fixed_Q", "fixed_bpp")
    ]
    fig, axes = plt.subplots(len(row_specs), len(names) + 1,
                             figsize=(1.9 * (len(names) + 1), 2.1 * len(row_specs)),
                             layout="constrained")  # fmt: skip
    for r, (role, mode) in enumerate(row_specs):
        sub = art[(art["role"] == role) & (art["mode"] == mode)].set_index("table")
        image = sub["image"].iloc[0]
        orig = load_rgb(Path(cfg["data_dir"]) / f"{image}.png")
        oy, ox = crop_origin(orig, size, smooth=role == "smooth")
        window = (slice(oy, oy + size), slice(ox, ox + size))
        cells = [("original", orig)] + [
            (n, load_rgb(res / "decoded" / sub.loc[n, "file"])) for n in names
        ]
        for c, (name, img) in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(img[window], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if name == "original":
                ax.set_title(f"{image} ({role})\ncrop at ({oy}, {ox})")
                ax.set_ylabel(f"Q = {cfg['artifact_Q']}" if mode == "fixed_Q"
                              else f"≈ {cfg['artifact_bpp']} bpp")  # fmt: skip
            else:
                m = sub.loc[name]
                ax.set_title(f"{name}, Q = {m['Q']}\n{m['bpp']:.2f} bpp, {m['psnr']:.1f} dB")
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(COLORS[name])
                    spine.set_linewidth(2)
    fig.suptitle(f"Compression artifacts, {size}×{size} crops (nearest-neighbour zoom)")
    save(fig, out / "fig5_artifacts.png", cfg["dpi"])


def main() -> None:
    """Write all figures."""
    cfg = load_config()
    res, out = Path(cfg["results_dir"]), Path(cfg["figures_dir"])
    out.mkdir(exist_ok=True)
    art = pd.read_csv(res / "artifacts.csv")
    picks = art.groupby("role")["image"].first().to_dict()
    fig_tables(cfg, out)
    fig_block(cfg, picks, out)
    fig_rd(cfg, res, out)
    fig_diff(cfg, res, out)
    fig_artifacts(cfg, res, out)


if __name__ == "__main__":
    main()
