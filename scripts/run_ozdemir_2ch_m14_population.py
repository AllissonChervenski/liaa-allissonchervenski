#!/usr/bin/env python3
"""Run Full Population Benchmark (S1..S40) for M14 on Ozdemir 2-Channel Configuration.

Evaluates all 40 subjects from Ozdemir et al. using only the first 2 channels (2CH, 86 features):
  1. `M14a_enhanced_lda`: Canonical LDA directly on the 86 multi-domain features
  2. `M14_rich_supcon_mlp_int8`: SupCon-pretrained Residual MLP (BatchNorm-folded INT8)
  Combined with Passo 1 (Causal Majority Vote & Soft Voting K in [1, 3, 5, 7, 9]).

Outputs:
  - JSON results: reports/dtw_hybrid_benchmark/ozdemir_2ch_m14_population_results.json
  - Markdown report: reports/dtw_hybrid_benchmark/ozdemir_2ch_m14_population_report.md
  - Incremental checkpoints: reports/dtw_hybrid_benchmark/ozdemir_2ch_m14_checkpoints/
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_ozdemir_quantization_and_channels import (  # noqa: E402
    V_FS_MV as OZDEMIR_V_FS_MV,
    load_ozdemir_recording,
    quantize_signal as quantize_ozdemir,
    segment_ozdemir_windows,
)
from scripts.run_rich_features_m14_benchmark import (  # noqa: E402
    _evaluate_enhanced_lda,
    compute_m14_hardware_metrics,
)
from scripts.run_supcon_cnn2d_benchmark import _evaluate_smoothing_sweeps  # noqa: E402
from semg_baseline.thresholds import ThresholdCalibrator  # noqa: E402
from src.features.enhanced_features import EnhancedSemgFeatureExtractor  # noqa: E402
from src.models.train_rich_supcon_mlp import train_and_quantize_rich_supcon_mlp  # noqa: E402

OUT_DIR = ROOT / "reports" / "dtw_hybrid_benchmark"
CKPT_DIR = OUT_DIR / "ozdemir_2ch_m14_checkpoints"
OUT_JSON = OUT_DIR / "ozdemir_2ch_m14_population_results.json"
OUT_MD = OUT_DIR / "ozdemir_2ch_m14_population_report.md"


def run_subject(sid: str) -> dict[str, Any]:
    ckpt_path = CKPT_DIR / f"{sid}.json"
    if ckpt_path.exists():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    t_sub = time.time()
    raw_oz = load_ozdemir_recording(sid, ROOT / "data" / "raw" / "ozdemir", use_filtered=True)
    q_oz = quantize_ozdemir(raw_oz, precision="int16", v_max=OZDEMIR_V_FS_MV)
    win_oz, lbl_oz, reps_oz = segment_ozdemir_windows(q_oz, fs=2000)

    tr_mask = np.isin(reps_oz, [1, 3, 4])
    te_mask = np.isin(reps_oz, [2, 5])
    tr_lbl = lbl_oz[tr_mask]
    te_lbl = lbl_oz[te_mask]
    te_reps = reps_oz[te_mask]

    diffs = np.where((te_lbl[1:] != te_lbl[:-1]) | (te_reps[1:] != te_reps[:-1]))[0] + 1
    boundaries = [0] + diffs.tolist()

    c = 2
    tr_win = win_oz[tr_mask][:, :, :c]
    te_win = win_oz[te_mask][:, :, :c]

    calib = ThresholdCalibrator(default_r=0.5, num_channels=c).calibrate(
        tr_win, tr_lbl, rest_label=0, r_multiplier=0.5
    )
    ext = EnhancedSemgFeatureExtractor(epsilon=calib.epsilon_channels, num_channels=c, fs=2000.0)
    X_tr = ext.extract(tr_win)
    X_te = ext.extract(te_win)

    lda_res = _evaluate_enhanced_lda(X_tr, tr_lbl, X_te, te_lbl, boundaries, num_classes=10)

    art, _, _, int8_p, int8_l = train_and_quantize_rich_supcon_mlp(
        dataset_name="ozdemir_2ch",
        subject_id=sid,
        num_channels=c,
        X_tr=X_tr,
        tr_lbl=tr_lbl,
        X_te=X_te,
        te_lbl=te_lbl,
        num_classes=10,
        hidden1=96,
        hidden2=48,
        supcon_epochs=20,
        finetune_epochs=30,
        batch_size=256,
        seed=42,
    )

    base_acc_pct = art.int8_top1_acc * 100.0
    base_f1_pct = art.int8_macro_f1 * 100.0
    mv_sweep, sv_sweep = _evaluate_smoothing_sweeps(
        te_lbl, int8_p, int8_l, boundaries, base_acc_pct, base_f1_pct
    )
    hw = compute_m14_hardware_metrics(art, acc_pct=base_acc_pct)
    hw_k5 = compute_m14_hardware_metrics(art, acc_pct=sv_sweep[2]["top1_accuracy_pct"])

    res = {
        "subject_id": sid,
        "num_channels": c,
        "num_features": ext.total_dim,
        "num_train_windows": int(len(tr_lbl)),
        "num_test_windows": int(len(te_lbl)),
        "elapsed_sec": round(time.time() - t_sub, 2),
        "enhanced_lda": lda_res,
        "fp32_top1_pct": round(art.fp32_top1_acc * 100.0, 2),
        "fp32_macro_f1_pct": round(art.fp32_macro_f1 * 100.0, 2),
        "int8_top1_pct": round(base_acc_pct, 2),
        "int8_macro_f1_pct": round(base_f1_pct, 2),
        "quant_drop_pct": round((art.fp32_top1_acc - art.int8_top1_acc) * 100.0, 2),
        "mv_k5_pct": mv_sweep[2]["top1_accuracy_pct"],
        "mv_k9_pct": mv_sweep[4]["top1_accuracy_pct"],
        "soft_k5_pct": sv_sweep[2]["top1_accuracy_pct"],
        "soft_k7_pct": sv_sweep[3]["top1_accuracy_pct"],
        "soft_k9_pct": sv_sweep[4]["top1_accuracy_pct"],
        "hardware": hw,
        "hardware_with_k5": hw_k5,
    }
    ckpt_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 2),
        "std": round(float(np.std(arr, ddof=1)), 2),
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    subjects = [f"S{i}" for i in range(1, 41)]
    per_subject: list[dict[str, Any]] = []

    print("=================================================================")
    print("OZDEMIR 2-CHANNEL POPULATION BENCHMARK (S1..S40) — M14 & ENH-LDA")
    print("=================================================================", flush=True)

    for idx, sid in enumerate(subjects, 1):
        res = run_subject(sid)
        per_subject.append(res)
        print(
            f"[{idx:02d}/40] {sid:3s} | Enh-LDA={res['enhanced_lda']['raw_top1_pct']:5.2f}% "
            f"(K9={res['enhanced_lda']['soft_k9_pct']:5.2f}%) | "
            f"M14 FP32={res['fp32_top1_pct']:5.2f}% | INT8={res['int8_top1_pct']:5.2f}% | "
            f"Soft K5={res['soft_k5_pct']:5.2f}% | Soft K7={res['soft_k7_pct']:5.2f}% | "
            f"Soft K9={res['soft_k9_pct']:5.2f}% ({res['elapsed_sec']:.1f}s)",
            flush=True,
        )

    summary = {
        "num_subjects": len(per_subject),
        "num_channels": 2,
        "num_features": 86,
        "num_classes": 10,
        "enhanced_lda_raw_pct": _stats([r["enhanced_lda"]["raw_top1_pct"] for r in per_subject]),
        "enhanced_lda_soft_k5_pct": _stats([r["enhanced_lda"]["soft_k5_pct"] for r in per_subject]),
        "enhanced_lda_soft_k9_pct": _stats([r["enhanced_lda"]["soft_k9_pct"] for r in per_subject]),
        "m14_fp32_pct": _stats([r["fp32_top1_pct"] for r in per_subject]),
        "m14_int8_k1_pct": _stats([r["int8_top1_pct"] for r in per_subject]),
        "m14_mv_k5_pct": _stats([r["mv_k5_pct"] for r in per_subject]),
        "m14_mv_k9_pct": _stats([r["mv_k9_pct"] for r in per_subject]),
        "m14_soft_k5_pct": _stats([r["soft_k5_pct"] for r in per_subject]),
        "m14_soft_k7_pct": _stats([r["soft_k7_pct"] for r in per_subject]),
        "m14_soft_k9_pct": _stats([r["soft_k9_pct"] for r in per_subject]),
        "subjects_ge_80_int8_k1": sum(1 for r in per_subject if r["int8_top1_pct"] >= 80.0),
        "subjects_ge_80_soft_k5": sum(1 for r in per_subject if r["soft_k5_pct"] >= 80.0),
        "subjects_ge_80_soft_k9": sum(1 for r in per_subject if r["soft_k9_pct"] >= 80.0),
        "subjects_ge_80_enh_lda_k9": sum(1 for r in per_subject if r["enhanced_lda"]["soft_k9_pct"] >= 80.0),
    }

    payload = {
        "benchmark": "Ozdemir 2CH Full Population (S1..S40) — M14 Feature-Rich (86 Features) + SupCon MLP INT8",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "summary": summary,
        "subjects": per_subject,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Benchmark Populacional Ozdemir 2 Canais (S1–S40) — Modelo M14 (86 Features + SupCon MLP INT8)",
        "",
        f"**Data:** {payload['timestamp']} | **Tempo Total:** {payload['total_elapsed_sec']:.1f} s | **Sujeitos:** 40 (`S1` a `S40`) | **Canais:** 2CH (86 features)",
        "",
        "## 1. Resumo Populacional (N = 40 Sujeitos, LOTO [2, 5])",
        "",
        "| Modelo / Configuração | Média ± DP | Mínimo | Máximo | Sujeitos ≥ 80% |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **M14a Enh-LDA Raw (K=1)** | {summary['enhanced_lda_raw_pct']['mean']:.2f} ± {summary['enhanced_lda_raw_pct']['std']:.2f}% | {summary['enhanced_lda_raw_pct']['min']:.2f}% | {summary['enhanced_lda_raw_pct']['max']:.2f}% | — |",
        f"| **M14a Enh-LDA + Soft Voting (K=5)** | {summary['enhanced_lda_soft_k5_pct']['mean']:.2f} ± {summary['enhanced_lda_soft_k5_pct']['std']:.2f}% | {summary['enhanced_lda_soft_k5_pct']['min']:.2f}% | {summary['enhanced_lda_soft_k5_pct']['max']:.2f}% | — |",
        f"| **M14a Enh-LDA + Soft Voting (K=9)** | {summary['enhanced_lda_soft_k9_pct']['mean']:.2f} ± {summary['enhanced_lda_soft_k9_pct']['std']:.2f}% | {summary['enhanced_lda_soft_k9_pct']['min']:.2f}% | {summary['enhanced_lda_soft_k9_pct']['max']:.2f}% | {summary['subjects_ge_80_enh_lda_k9']}/40 |",
        f"| **M14 SupCon MLP FP32 (K=1)** | {summary['m14_fp32_pct']['mean']:.2f} ± {summary['m14_fp32_pct']['std']:.2f}% | {summary['m14_fp32_pct']['min']:.2f}% | {summary['m14_fp32_pct']['max']:.2f}% | — |",
        f"| **M14 SupCon MLP INT8 (K=1)** | {summary['m14_int8_k1_pct']['mean']:.2f} ± {summary['m14_int8_k1_pct']['std']:.2f}% | {summary['m14_int8_k1_pct']['min']:.2f}% | {summary['m14_int8_k1_pct']['max']:.2f}% | {summary['subjects_ge_80_int8_k1']}/40 |",
        f"| **M14 INT8 + MV (K=5)** | {summary['m14_mv_k5_pct']['mean']:.2f} ± {summary['m14_mv_k5_pct']['std']:.2f}% | {summary['m14_mv_k5_pct']['min']:.2f}% | {summary['m14_mv_k5_pct']['max']:.2f}% | — |",
        f"| **M14 INT8 + Soft Voting (K=5, 200ms)** | **{summary['m14_soft_k5_pct']['mean']:.2f} ± {summary['m14_soft_k5_pct']['std']:.2f}%** | {summary['m14_soft_k5_pct']['min']:.2f}% | {summary['m14_soft_k5_pct']['max']:.2f}% | {summary['subjects_ge_80_soft_k5']}/40 |",
        f"| **M14 INT8 + Soft Voting (K=7, 300ms)** | **{summary['m14_soft_k7_pct']['mean']:.2f} ± {summary['m14_soft_k7_pct']['std']:.2f}%** | {summary['m14_soft_k7_pct']['min']:.2f}% | {summary['m14_soft_k7_pct']['max']:.2f}% | — |",
        f"| **M14 INT8 + Soft Voting (K=9, 400ms)** | **{summary['m14_soft_k9_pct']['mean']:.2f} ± {summary['m14_soft_k9_pct']['std']:.2f}%** | {summary['m14_soft_k9_pct']['min']:.2f}% | {summary['m14_soft_k9_pct']['max']:.2f}% | {summary['subjects_ge_80_soft_k9']}/40 |",
        "",
        "## 2. Resultados Individuais (S1 a S40)",
        "",
        "| Sujeito | Enh-LDA (K=1) | Enh-LDA (Soft K=9) | M14 FP32 (K=1) | M14 INT8 (K=1) | M14 Soft (K=5) | M14 Soft (K=7) | M14 Soft (K=9) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in per_subject:
        md_lines.append(
            f"| {r['subject_id']} | {r['enhanced_lda']['raw_top1_pct']:.2f}% | {r['enhanced_lda']['soft_k9_pct']:.2f}% | "
            f"{r['fp32_top1_pct']:.2f}% | {r['int8_top1_pct']:.2f}% | {r['soft_k5_pct']:.2f}% | "
            f"{r['soft_k7_pct']:.2f}% | {r['soft_k9_pct']:.2f}% |"
        )
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n=================================================================")
    print(f"DONE in {payload['total_elapsed_sec']:.1f}s")
    print(
        f"M14 INT8 (K=1): {summary['m14_int8_k1_pct']['mean']:.2f} ± {summary['m14_int8_k1_pct']['std']:.2f}% | "
        f"Soft K5: {summary['m14_soft_k5_pct']['mean']:.2f}% | "
        f"Soft K9: {summary['m14_soft_k9_pct']['mean']:.2f}% "
        f"({summary['subjects_ge_80_soft_k9']}/40 subjects >= 80%)"
    )
    print(f"Saved: {OUT_JSON} and {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
