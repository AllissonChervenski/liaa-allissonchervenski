#!/usr/bin/env python3
"""Train and evaluate M01 (Micro-LDA Q7), M02 (CNN-1D INT8), and M14 (86D SupCon MLP INT8)
on live 2-channel Sichiray sEMG recordings (0: Repouso, 1: Fechar, 2: Abrir).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal as sp_sig

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semg_baseline.features import TimeDomainFeatureExtractor
from semg_baseline.lda import CanonicalLdaTrainer, PriorType
from semg_baseline.scaling import FeatureScaler
from semg_baseline.thresholds import ThresholdCalibrator
from src.export.export_micro_lda_c_header import quantize_lda_weights_q7
from src.features.enhanced_features import EnhancedSemgFeatureExtractor
from src.models.train_cnn1d_quantized import train_and_quantize_dataset
from src.models.train_rich_supcon_mlp import train_and_quantize_rich_supcon_mlp
from scripts.run_supcon_cnn2d_benchmark import _evaluate_smoothing_sweeps


CLASS_NAMES = ["0:Repouso", "1:Fechar", "2:Abrir"]


def clean_segment(seg: np.ndarray, fs: float = 2000.0) -> np.ndarray:
    x = seg.astype(np.float64)
    for f0 in (60.0, 120.0, 180.0):
        b, a = sp_sig.iirnotch(w0=f0, Q=25.0, fs=fs)
        x = sp_sig.filtfilt(b, a, x, axis=0)
    sos = sp_sig.butter(4, [20.0, 450.0], btype="bandpass", fs=fs, output="sos")
    x = sp_sig.sosfiltfilt(sos, x, axis=0)
    # Normalize to approximate mV scale (1650 mV / 2048)
    return (x * (1650.0 / 2048.0)).astype(np.float32)


def build_windows(npz_path: Path, trim_samples: int = 800, win_len: int = 400, stride: int = 100):
    d = np.load(npz_path)
    signals = d["signals"]
    labels = d["labels"]
    reps = d["reps"]
    fs = float(d["fs"])

    tr_win, tr_lbl = [], []
    te_win, te_lbl, te_rep = [], [], []

    for rep in sorted(np.unique(reps)):
        for gid in sorted(np.unique(labels)):
            mask = (reps == rep) & (labels == gid)
            seg = signals[mask]
            if len(seg) <= 2 * trim_samples + win_len:
                continue
            seg_c = clean_segment(seg[trim_samples:-trim_samples], fs=fs)
            wins = np.stack(
                [seg_c[i : i + win_len] for i in range(0, len(seg_c) - win_len + 1, stride)],
                axis=0,
            )
            lbls = np.full(len(wins), gid, dtype=np.int64)
            if rep in (1, 3, 4):
                tr_win.append(wins)
                tr_lbl.append(lbls)
            else:
                te_win.append(wins)
                te_lbl.append(lbls)
                te_rep.append(np.full(len(wins), rep, dtype=np.int64))

    return (
        np.vstack(tr_win).astype(np.float32),
        np.concatenate(tr_lbl),
        np.vstack(te_win).astype(np.float32),
        np.concatenate(te_lbl),
        np.concatenate(te_rep),
    )


def conf_mat(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int = 3) -> np.ndarray:
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1
    return cm


def print_cm(title: str, cm: np.ndarray) -> None:
    acc = 100.0 * np.trace(cm) / max(np.sum(cm), 1)
    print(f"\n--- {title} | Acc={acc:.2f}% (N={np.sum(cm)}) ---")
    header = "Real \\ Pred | " + " | ".join(f"{n:>9s}" for n in CLASS_NAMES)
    print(header)
    for i, name in enumerate(CLASS_NAMES):
        row_s = cm[i].sum()
        cells = " | ".join(f"{cm[i,j]:4d}({100*cm[i,j]/max(row_s,1):3.0f}%)" for j in range(3))
        print(f"{name:11s} | {cells}")


def main() -> None:
    npz_path = Path("data/raw/live_2ch/subject_live.npz")
    tr_win, tr_lbl, te_win, te_lbl, te_rep = build_windows(npz_path)
    print(f"Janelas LOTO: Treino [1,3,4]={len(tr_win)} | Teste [2,5]={len(te_win)} | Shape={tr_win.shape[1:]}")

    # 1. M01 Micro-LDA Q7
    calib = ThresholdCalibrator(default_r=0.5, num_channels=2).calibrate(
        tr_win, tr_lbl, rest_label=0, r_multiplier=0.5
    )
    ext_td = TimeDomainFeatureExtractor(epsilon=calib.epsilon_channels, num_channels=2)
    X_tr_td = ext_td.extract(tr_win).astype(np.float32)
    X_te_td = ext_td.extract(te_win).astype(np.float32)
    sc = FeatureScaler()
    X_tr_td_n = sc.fit_transform(X_tr_td)
    X_te_td_n = sc.transform(X_te_td)
    lda = CanonicalLdaTrainer(prior_type=PriorType.UNIFORM, num_classes=3)
    lda.fit(X_tr_td_n, tr_lbl)
    art_lda = lda.get_model_artifacts()
    cq7, ws = quantize_lda_weights_q7(art_lda.coef_.astype(np.float32))
    W_q7 = cq7.astype(np.float32) * ws[:, None]
    y_pred_m01 = art_lda.classes_[np.argmax(X_te_td_n @ W_q7.T + art_lda.intercept_[None, :], axis=1)]
    print_cm("M01 Micro-LDA Q7 (10D)", conf_mat(te_lbl, y_pred_m01))

    # 2. M02 CNN-1D INT8
    art_cnn, _, _, y_pred_m02, _ = train_and_quantize_dataset(
        dataset_name="live_2ch",
        subject_id="USER",
        train_win=tr_win,
        train_lbl=tr_lbl,
        test_win=te_win,
        test_lbl=te_lbl,
        X_tr_aux=X_tr_td,
        X_te_aux=X_te_td,
        num_classes=3,
        epochs=30,
        seed=42,
    )
    print_cm("M02 CNN-1D INT8", conf_mat(te_lbl, y_pred_m02))

    # 3. M14 (86D + SupCon MLP INT8)
    ext_m14 = EnhancedSemgFeatureExtractor(epsilon=calib.epsilon_channels, num_channels=2, fs=2000.0)
    X_tr_14 = ext_m14.extract(tr_win)
    X_te_14 = ext_m14.extract(te_win)
    art_m14, _, _, y_pred_m14, logits_m14 = train_and_quantize_rich_supcon_mlp(
        dataset_name="live_2ch",
        subject_id="USER",
        num_channels=2,
        X_tr=X_tr_14,
        tr_lbl=tr_lbl,
        X_te=X_te_14,
        te_lbl=te_lbl,
        num_classes=3,
        hidden1=96,
        hidden2=48,
        supcon_epochs=20,
        finetune_epochs=30,
        batch_size=64,
        seed=42,
    )
    print_cm("M14 SupCon MLP INT8 (K=1)", conf_mat(te_lbl, y_pred_m14))

    diffs = np.where((te_lbl[1:] != te_lbl[:-1]) | (te_rep[1:] != te_rep[:-1]))[0] + 1
    boundaries = [0] + diffs.tolist()
    _, sv = _evaluate_smoothing_sweeps(
        te_lbl, y_pred_m14, logits_m14, boundaries, art_m14.int8_top1_acc * 100.0, art_m14.int8_macro_f1 * 100.0
    )
    print(f"\nM14 INT8 + Soft Voting (K=5, 200ms): {sv[2]['top1_accuracy_pct']:.2f}%")


if __name__ == "__main__":
    main()
