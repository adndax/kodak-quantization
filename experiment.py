"""Experiments of CLAUDE.md §6: table comparison, artifact samples, Pillow validation."""

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.stats import wilcoxon

import codec
import metrics

N_IMAGES = 24
BASELINE = "standard"
Q_MIN, Q_MAX = 1, 100


def load_config(path: str = "config.yaml") -> dict:
    """Read all parameters."""
    with open(path) as f:
        return yaml.safe_load(f)


def load_images(data_dir: str) -> dict[str, np.ndarray]:
    """All Kodak images as uint8 RGB, keyed by file stem (kodim01 ... kodim24)."""
    paths = sorted(Path(data_dir).glob("kodim*.png"))
    if len(paths) != N_IMAGES:
        raise FileNotFoundError(f"expected {N_IMAGES} Kodak PNGs in {data_dir}, found {len(paths)}")
    return {p.stem: np.asarray(Image.open(p).convert("RGB")) for p in paths}


# --- 1. Main: table comparison -------------------------------------------------


def run_main(images: dict[str, np.ndarray], cfg: dict) -> pd.DataFrame:
    """Every (image, table, Q): bits, bpp, cr, mse, psnr, ssim."""
    rows = []
    for name, img in images.items():
        for table in cfg["tables"]:
            for q in cfg["Q_list"]:
                dec, bits = codec.compress(img, table, q, cfg)
                m = metrics.evaluate(img, dec, bits, cfg["ssim"])
                rows.append({"image": name, "table": table, "Q": q, **m})
        print(f"  main: {name} done")
    return pd.DataFrame(rows)


def interpolate_at_bpp(runs: pd.DataFrame, targets: list[float]) -> pd.DataFrame:
    """Per image and table, PSNR/SSIM at each target bpp, linear, no extrapolation."""
    rows = []
    for (image, table), g in runs.groupby(["image", "table"], sort=False):
        g = g.sort_values("bpp")
        x = g["bpp"].to_numpy()
        for t in targets:
            inside = x[0] <= t <= x[-1]
            rows.append(
                {
                    "image": image,
                    "table": table,
                    "bpp": t,
                    "psnr": np.interp(t, x, g["psnr"]) if inside else np.nan,
                    "ssim": np.interp(t, x, g["ssim"]) if inside else np.nan,
                }
            )
    return pd.DataFrame(rows)


def paired_test(diff: pd.Series) -> float:
    """Two-sided Wilcoxon signed-rank p-value of paired differences (NaN if undefined)."""
    d = diff.dropna()
    if len(d) == 0 or np.allclose(d, 0):
        return float("nan")
    return float(wilcoxon(d).pvalue)


def summarize_at_bpp(at: pd.DataFrame, min_n: int) -> pd.DataFrame:
    """Mean ± std per table and target bpp, paired difference vs the baseline + Wilcoxon p.

    Targets reached by fewer than min_n images are out of range: n is kept, statistics are NaN.
    """
    wide = at.pivot_table(index=["image", "bpp"], columns="table", values=["psnr", "ssim"])
    rows = []
    for table in at["table"].unique():
        for t in sorted(at["bpp"].unique()):
            sub = wide.xs(t, level="bpp")
            row = {"table": table, "bpp": t}
            for metric in ("psnr", "ssim"):
                own = sub[(metric, table)]
                n = int(own.notna().sum())
                if n < min_n:
                    own = own * np.nan
                diff = own - sub[(metric, BASELINE)]
                row |= {
                    "n": n,
                    f"{metric}_mean": own.mean(),
                    f"{metric}_std": own.std(),
                    f"d{metric}_mean": diff.mean(),
                    f"d{metric}_std": diff.std(),
                    f"p_{metric}": paired_test(diff) if table != BASELINE else np.nan,
                }
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std over the images per table and Q (points of the RD curves)."""
    agg = runs.groupby(["table", "Q"], sort=False)[["bpp", "cr", "psnr", "ssim"]]
    out = agg.agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


# --- 2. Artifacts --------------------------------------------------------------


def pick_artifact_images(runs: pd.DataFrame, cfg: dict) -> dict[str, str]:
    """Textured / smooth image = highest / lowest bpp with the baseline at Q = 50."""
    ref = runs[(runs["table"] == BASELINE) & (runs["Q"] == cfg["figure_Q"])].set_index("image")
    return {"textured": ref["bpp"].idxmax(), "smooth": ref["bpp"].idxmin()}


def q_for_bpp(img: np.ndarray, table: str, target: float, cfg: dict) -> int:
    """Integer Q whose bpp is closest to target (bpp is non-decreasing in Q)."""
    cache: dict[int, float] = {}

    def rate(q: int) -> float:
        if q not in cache:
            cache[q] = metrics.bpp(
                codec.count_bits(codec.encode(img, *codec.qtables(table, q, cfg))), img.shape
            )
        return cache[q]

    lo, hi = Q_MIN, Q_MAX
    while lo < hi:  # smallest Q with bpp >= target
        mid = (lo + hi) // 2
        lo, hi = (mid + 1, hi) if rate(mid) < target else (lo, mid)
    candidates = [q for q in (lo - 1, lo) if q >= Q_MIN]
    return min(candidates, key=lambda q: abs(rate(q) - target))


def run_artifacts(
    images: dict[str, np.ndarray], picks: dict[str, str], cfg: dict, out: Path
) -> pd.DataFrame:
    """Decoded samples of the picked images per design at artifact_Q and at artifact_bpp."""
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for role, name in picks.items():
        img = images[name]
        for table in cfg["tables"]:
            settings = {
                "fixed_Q": cfg["artifact_Q"],
                "fixed_bpp": q_for_bpp(img, table, cfg["artifact_bpp"], cfg),
            }
            for mode, q in settings.items():
                dec, bits = codec.compress(img, table, q, cfg)
                file = out / f"{name}_{table}_Q{q:03d}.png"
                Image.fromarray(dec).save(file)
                m = metrics.evaluate(img, dec, bits, cfg["ssim"])
                rows.append(
                    {
                        "role": role,
                        "image": name,
                        "table": table,
                        "mode": mode,
                        "Q": q,
                        "file": file.name,
                        **m,
                    }
                )
    return pd.DataFrame(rows)


# --- 3. Validation against Pillow ------------------------------------------------


def pillow_roundtrip(img: np.ndarray, q: int) -> tuple[np.ndarray, int]:
    """Pillow baseline JPEG (4:2:0, standard Huffman): decoded image, entropy-coded bits."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=q, subsampling=2, optimize=False)
    data = buf.getvalue()
    dec = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return dec, (len(data) - codec.jpeg_header_bytes(data)) * 8


def run_pillow(images: dict[str, np.ndarray], runs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Pillow metrics per (image, Q) next to ours for the baseline tables."""
    ours = runs[runs["table"] == BASELINE].set_index(["image", "Q"])
    rows = []
    for name, img in images.items():
        for q in cfg["Q_list"]:
            dec, bits = pillow_roundtrip(img, q)
            m = metrics.evaluate(img, dec, bits, cfg["ssim"])
            o = ours.loc[(name, q)]
            rows.append(
                {
                    "image": name,
                    "Q": q,
                    **m,
                    "ours_bpp": o["bpp"],
                    "ours_psnr": o["psnr"],
                    "ours_ssim": o["ssim"],
                    "bpp_rel_diff_pct": 100 * (o["bpp"] - m["bpp"]) / m["bpp"],
                    "dpsnr": o["psnr"] - m["psnr"],
                    "dssim": o["ssim"] - m["ssim"],
                }
            )
    return pd.DataFrame(rows)


def summarize_pillow(pil: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std per Q of Pillow, ours, and ours − Pillow."""
    df = pil.rename(columns={"bpp": "pillow_bpp", "psnr": "pillow_psnr", "ssim": "pillow_ssim"})
    cols = ["pillow_bpp", "ours_bpp", "bpp_rel_diff_pct", "pillow_psnr", "ours_psnr", "dpsnr"]
    cols += ["pillow_ssim", "ours_ssim", "dssim"]
    out = df.groupby("Q")[cols].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


# --- Markdown tables -------------------------------------------------------------


def pm(mean: float, std: float, digits: int) -> str:
    """'mean ± std' with fixed decimals."""
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def fmt_p(p: float) -> str:
    """p-value for a table cell."""
    return "–" if np.isnan(p) else (f"{p:.2e}" if p < 1e-3 else f"{p:.3f}")


def markdown(header: list[str], rows: list[list[str]]) -> str:
    """Simple GitHub Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def markdown_tables(at_sum: pd.DataFrame, pil_sum: pd.DataFrame, picks: dict[str, str]) -> str:
    """Paper tables as Markdown."""
    rows = [
        [
            r.table,
            f"{r.bpp:.1f}",
            str(r.n),
            *(
                [
                    pm(r.psnr_mean, r.psnr_std, 2),
                    pm(r.dpsnr_mean, r.dpsnr_std, 2),
                    fmt_p(r.p_psnr),
                    pm(r.ssim_mean, r.ssim_std, 4),
                    pm(r.dssim_mean, r.dssim_std, 4),
                    fmt_p(r.p_ssim),
                ]
                if np.isfinite(r.psnr_mean)
                else ["out of range"] + ["–"] * 5
            ),
        ]
        for r in at_sum.sort_values(["bpp", "table"]).itertuples()
    ]
    t1 = markdown(
        [
            "Table",
            "bpp",
            "n",
            "PSNR (dB)",
            "ΔPSNR vs standard",
            "p",
            "SSIM",
            "ΔSSIM vs standard",
            "p",
        ],
        rows,
    )
    rows = [
        [
            str(r.Q),
            f"{r.ours_bpp_mean:.3f}",
            f"{r.pillow_bpp_mean:.3f}",
            pm(r.bpp_rel_diff_pct_mean, r.bpp_rel_diff_pct_std, 2),
            pm(r.dpsnr_mean, r.dpsnr_std, 3),
            pm(r.dssim_mean, r.dssim_std, 4),
        ]
        for r in pil_sum.itertuples()
    ]
    t2 = markdown(["Q", "bpp (ours)", "bpp (Pillow)", "Δbpp (%)", "ΔPSNR (dB)", "ΔSSIM"], rows)
    return (
        "## Quality at equal bpp\n\n"
        "Mean ± std over the images that reach the target bpp (n; no extrapolation); "
        "p = Wilcoxon signed-rank test vs standard.\n\n"
        f"{t1}\n\n"
        "## Codec vs Pillow, standard tables (ours − Pillow, mean ± std over 24 images)\n\n"
        f"{t2}\n\n"
        "Artifact images (bpp at Q = 50, standard): "
        f"textured = {picks['textured']}, smooth = {picks['smooth']}\n"
    )


def main() -> None:
    """Run all experiments and write results/."""
    cfg = load_config()
    out = Path(cfg["results_dir"])
    out.mkdir(exist_ok=True)
    images = load_images(cfg["data_dir"])

    print("1. table comparison")
    runs = run_main(images, cfg)
    runs.to_csv(out / "runs.csv", index=False)
    summarize_runs(runs).to_csv(out / "runs_summary.csv", index=False)
    at = interpolate_at_bpp(runs, cfg["bpp_targets"])
    at.to_csv(out / "at_bpp.csv", index=False)
    at_sum = summarize_at_bpp(at, cfg["min_images_at_bpp"])
    at_sum.to_csv(out / "at_bpp_summary.csv", index=False)

    print("2. artifacts")
    picks = pick_artifact_images(runs, cfg)
    run_artifacts(images, picks, cfg, out / "decoded").to_csv(out / "artifacts.csv", index=False)

    print("3. Pillow validation")
    pil = run_pillow(images, runs, cfg)
    pil.to_csv(out / "pillow.csv", index=False)
    pil_sum = summarize_pillow(pil)
    pil_sum.to_csv(out / "pillow_summary.csv", index=False)

    md = markdown_tables(at_sum, pil_sum, picks)
    (out / "tables.md").write_text(md)
    summary = {
        "n_images": len(images),
        "tables": cfg["tables"],
        "Q_list": cfg["Q_list"],
        "artifact_images": picks,
        "at_bpp": json.loads(at_sum.to_json(orient="records")),  # NaN -> null
        "pillow": json.loads(pil_sum.to_json(orient="records")),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(md)


if __name__ == "__main__":
    main()
