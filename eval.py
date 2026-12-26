"""Evaluate C3Net predictions on COD benchmarks and compare with cscanet-v3.tex Table I.

Metrics (via py-sod-metrics):
    - S_alpha  (S-measure)
    - E_phi    (mean E-measure)
    - wF_beta  (weighted F-measure)
    - MAE      (Mean Absolute Error)

Example:
    python eval.py --pred_root ./Pred/C3Net_RS --data_root ./Data --ref RS_504
"""

import argparse
import os
from typing import Dict, List, Optional

import cv2
import numpy as np
from tqdm import tqdm

try:
    from py_sod_metrics import Emeasure, Fmeasure, MAE, Smeasure, WeightedFmeasure
except ImportError as exc:
    raise ImportError(
        "py-sod-metrics is required for evaluation. Install with: pip install py-sod-metrics"
    ) from exc


IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")

# Reference scores from V4/latex/cscanet-v3.tex Table I
CSCANET_V3_REF: Dict[str, Dict[str, Dict[str, float]]] = {
    "RS_504": {
        "CHAMELEON": {"Smeasure": 0.928, "Emeasure": 0.963, "wFmeasure": 0.887, "MAE": 0.019},
        "CAMO":      {"Smeasure": 0.902, "Emeasure": 0.942, "wFmeasure": 0.865, "MAE": 0.036},
        "COD10K":    {"Smeasure": 0.898, "Emeasure": 0.946, "wFmeasure": 0.829, "MAE": 0.018},
        "NC4K":      {"Smeasure": 0.910, "Emeasure": 0.945, "wFmeasure": 0.869, "MAE": 0.026},
    },
    "RS_416": {
        "CHAMELEON": {"Smeasure": 0.923, "Emeasure": 0.953, "wFmeasure": 0.867, "MAE": 0.022},
        "CAMO":      {"Smeasure": 0.901, "Emeasure": 0.939, "wFmeasure": 0.857, "MAE": 0.038},
        "COD10K":    {"Smeasure": 0.890, "Emeasure": 0.938, "wFmeasure": 0.808, "MAE": 0.021},
        "NC4K":      {"Smeasure": 0.909, "Emeasure": 0.941, "wFmeasure": 0.859, "MAE": 0.028},
    },
    "RS_384": {
        "CHAMELEON": {"Smeasure": 0.921, "Emeasure": 0.952, "wFmeasure": 0.866, "MAE": 0.020},
        "CAMO":      {"Smeasure": 0.901, "Emeasure": 0.939, "wFmeasure": 0.859, "MAE": 0.038},
        "COD10K":    {"Smeasure": 0.888, "Emeasure": 0.935, "wFmeasure": 0.806, "MAE": 0.020},
        "NC4K":      {"Smeasure": 0.906, "Emeasure": 0.939, "wFmeasure": 0.857, "MAE": 0.028},
    },
    "R_504": {
        "CHAMELEON": {"Smeasure": 0.920, "Emeasure": 0.958, "wFmeasure": 0.887, "MAE": 0.020},
        "CAMO":      {"Smeasure": 0.882, "Emeasure": 0.926, "wFmeasure": 0.849, "MAE": 0.044},
        "COD10K":    {"Smeasure": 0.883, "Emeasure": 0.929, "wFmeasure": 0.815, "MAE": 0.021},
        "NC4K":      {"Smeasure": 0.897, "Emeasure": 0.935, "wFmeasure": 0.859, "MAE": 0.031},
    },
    "S_504": {
        "CHAMELEON": {"Smeasure": 0.923, "Emeasure": 0.954, "wFmeasure": 0.868, "MAE": 0.021},
        "CAMO":      {"Smeasure": 0.900, "Emeasure": 0.933, "wFmeasure": 0.851, "MAE": 0.040},
        "COD10K":    {"Smeasure": 0.895, "Emeasure": 0.938, "wFmeasure": 0.812, "MAE": 0.020},
        "NC4K":      {"Smeasure": 0.910, "Emeasure": 0.940, "wFmeasure": 0.860, "MAE": 0.028},
    },
}


def read_gray_unicode(path: str) -> np.ndarray:
    """Unicode-safe grayscale image reader for Windows paths."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read grayscale image: {path}")
    return img


def list_by_stem(root: str) -> Dict[str, str]:
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Directory not found: {root}")
    return {
        os.path.splitext(name)[0]: os.path.join(root, name)
        for name in sorted(os.listdir(root))
        if name.lower().endswith(IMG_EXTENSIONS)
    }


def evaluate_dataset(pred_dir: str, gt_dir: str, desc: str = "", verbose: bool = True) -> Dict[str, float]:
    gts = list_by_stem(gt_dir)
    preds = list_by_stem(pred_dir)
    if not gts:
        raise RuntimeError(f"No ground-truth masks found in {gt_dir}")

    stems = sorted(gts.keys())
    missing: List[str] = []

    sm = Smeasure()
    em = Emeasure()
    wfm = WeightedFmeasure()
    fm = Fmeasure()
    mae = MAE()

    for stem in tqdm(stems, desc=desc or "Eval", disable=not verbose):
        if stem not in preds:
            missing.append(stem)
            continue
        gt = read_gray_unicode(gts[stem])
        pred = read_gray_unicode(preds[stem])
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

        sm.step(pred=pred, gt=gt)
        em.step(pred=pred, gt=gt)
        wfm.step(pred=pred, gt=gt)
        fm.step(pred=pred, gt=gt)
        mae.step(pred=pred, gt=gt)

    if missing:
        print(f"[WARN] {desc}: {len(missing)} prediction(s) missing, e.g. {missing[:3]}")

    return {
        "count": len(stems) - len(missing),
        "total_gt": len(stems),
        "Smeasure": float(sm.get_results()["sm"]),
        "Emeasure": float(em.get_results()["em"]["curve"].mean()),
        "wFmeasure": float(wfm.get_results()["wfm"]),
        "meanFm": float(fm.get_results()["fm"]["curve"].mean()),
        "MAE": float(mae.get_results()["mae"]),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate C3Net predictions on COD benchmarks")
    parser.add_argument("--pred_root", type=str, default="./Pred/C3Net_RS",
                        help="Root directory containing per-dataset prediction folders")
    parser.add_argument("--data_root", type=str, default="./Data",
                        help="Root directory containing per-dataset GT folders (<data_root>/<ds>/GT)")
    parser.add_argument("--datasets", type=str, nargs="+",
                        default=["CHAMELEON", "CAMO", "COD10K", "NC4K"])
    parser.add_argument("--ref", type=str, default="RS_504",
                        choices=["RS_504", "RS_416", "RS_384", "R_504", "S_504", "none"],
                        help="Reference row from cscanet-v3.tex Table I for comparison")
    parser.add_argument("--save_log", type=str, default=None,
                        help="Optional path to save evaluation summary text")
    return parser.parse_args()


def main():
    opt = parse_args()
    ref_table: Optional[Dict[str, Dict[str, float]]] = (
        None if opt.ref == "none" else CSCANET_V3_REF.get(opt.ref)
    )

    lines: List[str] = []
    header = (
        f"{'Dataset':<10} | {'Count':>6} | {'S_alpha':>8} | {'E_phi':>8} | "
        f"{'wF_beta':>8} | {'MAE':>8} | {'Max|Diff vs v3|':>15}"
    )
    sep = "-" * len(header)
    lines.append(header)
    lines.append(sep)

    all_within_tol = True
    for ds in opt.datasets:
        pred_dir = os.path.join(opt.pred_root, ds)
        gt_dir = os.path.join(opt.data_root, ds, "GT")
        if not os.path.isdir(pred_dir) or not os.path.isdir(gt_dir):
            print(f"[SKIP] {ds}: pred_dir={pred_dir} or gt_dir={gt_dir} not found")
            continue

        res = evaluate_dataset(pred_dir, gt_dir, desc=f"Eval [{ds}]")
        diff_str = "N/A"
        if ref_table and ds in ref_table:
            ref = ref_table[ds]
            diffs = {
                k: abs(round(res[k], 3) - ref[k])
                for k in ("Smeasure", "Emeasure", "wFmeasure", "MAE")
            }
            max_diff = max(diffs.values())
            if max_diff > 0.002:
                all_within_tol = False
            diff_str = f"{max_diff:.4f} (3-dec)"
            lines.append(
                f"{ds:<10} | {res['count']:>6d} | {res['Smeasure']:>8.4f} | {res['Emeasure']:>8.4f} | "
                f"{res['wFmeasure']:>8.4f} | {res['MAE']:>8.4f} | {diff_str:>15}"
            )
            lines.append(
                f"  -> v3 ref| {'':>6} | {ref['Smeasure']:>8.3f} | {ref['Emeasure']:>8.3f} | "
                f"{ref['wFmeasure']:>8.3f} | {ref['MAE']:>8.3f} | "
                f"dS={res['Smeasure']-ref['Smeasure']:+.4f}, dE={res['Emeasure']-ref['Emeasure']:+.4f}, "
                f"dF={res['wFmeasure']-ref['wFmeasure']:+.4f}, dM={res['MAE']-ref['MAE']:+.4f}"
            )
        else:
            lines.append(
                f"{ds:<10} | {res['count']:>6d} | {res['Smeasure']:>8.4f} | {res['Emeasure']:>8.4f} | "
                f"{res['wFmeasure']:>8.4f} | {res['MAE']:>8.4f} | {diff_str:>15}"
            )

    lines.append(sep)
    if ref_table:
        status = "MATCH (all metrics consistent with cscanet-v3.tex)" if all_within_tol else "CHECK DIFFS"
        lines.append(f"Reference: cscanet-v3.tex Table I ({opt.ref}) -> {status}")

    report = "\n".join(lines)
    print("\n" + report)

    if opt.save_log:
        os.makedirs(os.path.dirname(os.path.abspath(opt.save_log)), exist_ok=True)
        with open(opt.save_log, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"\nSaved evaluation report to: {opt.save_log}")


if __name__ == "__main__":
    main()
