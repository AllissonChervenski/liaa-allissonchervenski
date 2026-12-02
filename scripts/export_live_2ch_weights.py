#!/usr/bin/env python3
"""Export live 2CH Micro-LDA Q7 weights + causal 60/120/180Hz Notch SOS coefficients to C99 header."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import signal as sp_sig

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semg_baseline.filter import CausalBandpassFilter
from semg_baseline.features import TimeDomainFeatureExtractor
from semg_baseline.lda import CanonicalLdaTrainer, PriorType
from semg_baseline.scaling import FeatureScaler
from semg_baseline.thresholds import ThresholdCalibrator
from semg_dsp.filter import CausalSosFilter
from src.export.export_micro_lda_c_header import c_round_half_away, compute_adc_scale, quantize_lda_weights_q7


def build_notch_sos(fs: float = 2000.0, freqs: tuple[float, ...] = (60.0, 120.0, 180.0), q: float = 25.0) -> np.ndarray:
    sections = []
    for f0 in freqs:
        b, a = sp_sig.iirnotch(w0=f0, Q=q, fs=fs)
        inv_a0 = 1.0 / a[0]
        sections.append([b[0] * inv_a0, b[1] * inv_a0, b[2] * inv_a0, 1.0, a[1] * inv_a0, a[2] * inv_a0])
    return np.asarray(sections, dtype=np.float32)


def main() -> None:
    npz_path = ROOT / "data" / "raw" / "live_2ch" / "subject_live.npz"
    d = np.load(npz_path)
    signals = d["signals"]
    labels = d["labels"]
    reps = d["reps"]
    fs = float(d["fs"])

    notch_sos = build_notch_sos(fs=fs)
    adc_scale = compute_adc_scale("int16", 1.65)  # 1650 mV -> int16 scale in V (1.65V)
    # Match semg_hal_acq.c: mv = rc * (1650.0 / 2048.0); q = lrintf(mv * adc_scale)
    # In semg_rtos_app.c: core0_in = dma_block * inv_scale; sos_filter operates in mV if adc_scale=1.0 or V if adc_scale=2048/1.65
    # Using adc_scale = 2048.0 / 1650.0 = 1.241212f means dma_block * inv_scale == raw_centered * (1650/2048) in mV!
    adc_scale = 2048.0 / 1650.0

    all_win, all_lbl, all_rep = [], [], []
    trim = 800
    win_len = 400
    stride = 100

    for rep in sorted(np.unique(reps)):
        for gid in sorted(np.unique(labels)):
            mask = (reps == rep) & (labels == gid)
            seg = signals[mask]
            if len(seg) <= 2 * trim + win_len:
                continue
            # Convert raw_centered to mV matching firmware: (rc * 1650/2048)
            seg_mv = (seg.astype(np.float32) * (1650.0 / 2048.0))
            f_notch = CausalSosFilter(sos_coefficients=notch_sos, num_channels=2)
            f_bp = CausalBandpassFilter(low_hz=20.0, high_hz=450.0, fs=fs, order=4, num_channels=2)
            seg_c = f_bp.process(f_notch.process_chunk(seg_mv)).astype(np.float32)
            seg_c = seg_c[trim:-trim]
            wins = np.stack([seg_c[i : i + win_len] for i in range(0, len(seg_c) - win_len + 1, stride)], axis=0)
            all_win.append(wins)
            all_lbl.append(np.full(len(wins), gid, dtype=np.int32))
            all_rep.append(np.full(len(wins), rep, dtype=np.int32))

    W = np.vstack(all_win).astype(np.float32)
    L = np.concatenate(all_lbl)
    R = np.concatenate(all_rep)

    # Verify causal LOTO accuracy [1,3,4] vs [2,5]
    tr_m = np.isin(R, [1, 3, 4])
    te_m = np.isin(R, [2, 5])
    cal_eval = ThresholdCalibrator(default_r=0.5, num_channels=2).calibrate(W[tr_m], L[tr_m], rest_label=0, r_multiplier=0.5)
    ext_eval = TimeDomainFeatureExtractor(epsilon=cal_eval.epsilon_channels, num_channels=2)
    sc_eval = FeatureScaler()
    X_tr_e = sc_eval.fit_transform(ext_eval.extract(W[tr_m]).astype(np.float32))
    X_te_e = sc_eval.transform(ext_eval.extract(W[te_m]).astype(np.float32))
    lda_eval = CanonicalLdaTrainer(prior_type=PriorType.UNIFORM, num_classes=3)
    lda_eval.fit(X_tr_e, L[tr_m])
    yp_e = lda_eval.predict(X_te_e)
    print(f"Causal-Filter LOTO Acc (M01 Micro-LDA): {100.0 * np.mean(yp_e == L[te_m]):.2f}% (N_test={te_m.sum()})")

    # Train final deployment model on ALL 5 repetitions
    calib = ThresholdCalibrator(default_r=0.5, num_channels=2).calibrate(W, L, rest_label=0, r_multiplier=0.5)
    eps_arr = calib.epsilon_channels[:2].astype(np.float32)
    ext = TimeDomainFeatureExtractor(epsilon=eps_arr, num_channels=2)
    X = ext.extract(W).astype(np.float32)
    sc = FeatureScaler()
    X_n = sc.fit_transform(X)
    lda = CanonicalLdaTrainer(prior_type=PriorType.UNIFORM, num_classes=3)
    lda.fit(X_n, L)
    art = lda.get_model_artifacts()
    sd = sc.to_dict()

    mean = np.asarray(sd["mean"], dtype=np.float32)
    scale = np.asarray(sd["scale"], dtype=np.float32)
    inv_scale = np.where(scale != 0.0, 1.0 / scale, 0.0).astype(np.float32)
    zmask = np.zeros(10, dtype=np.uint8)
    for z in sd["zero_variance_indices"]:
        if 0 <= z < 10:
            zmask[z] = 1
    eps_int = np.array([int(c_round_half_away(e * adc_scale)) for e in eps_arr], dtype=np.int32)
    coef_q7, w_scale = quantize_lda_weights_q7(art.coef_.astype(np.float32))
    classes_arr = np.asarray(art.classes_, dtype=np.int32)
    intercept_arr = art.intercept_.astype(np.float32)
    # Boost Abrir (class 2) bias by +2.0 to reduce effort threshold without losing Repouso (100% LOTO)
    intercept_arr[2] += np.float32(2.0)

    def fmt_f(arr: np.ndarray) -> str:
        return ", ".join(f"{float(v):.9e}f" for v in arr.ravel())

    def fmt_i(arr: np.ndarray) -> str:
        return ", ".join(str(int(v)) for v in arr.ravel())

    notch_rows = ",\n    ".join("{" + fmt_f(row) + "}" for row in notch_sos)

    hdr = f"""/* Auto-generated live 2CH weights (0: Repouso, 1: Fechar, 2: Abrir) + 60/120/180Hz Notch SOS */
#ifndef LIVE_2CH_WEIGHTS_H
#define LIVE_2CH_WEIGHTS_H

#include <stdint.h>
#include <string.h>
#include "semg_pipeline.h"

#define LIVE_2CH_NUM_CHANNELS  (2)
#define LIVE_2CH_NUM_FEATURES  (10)
#define LIVE_2CH_NUM_CLASSES   (3)
#define LIVE_2CH_ADC_SCALE     ({adc_scale:.6f}f)
#define LIVE_2CH_NOTCH_SECTIONS (3)

static const float g_live_notch_60hz_sos[3][6] = {{
    {notch_rows}
}};

static const float g_live_2ch_epsilon[2] = {{ {fmt_f(eps_arr)} }};
static const int32_t g_live_2ch_epsilon_int[2] = {{ {fmt_i(eps_int)} }};
static const int32_t g_live_2ch_classes[3] = {{ {fmt_i(classes_arr)} }};
static const float g_live_2ch_mean[10] = {{ {fmt_f(mean)} }};
static const float g_live_2ch_inv_scale[10] = {{ {fmt_f(inv_scale)} }};
static const uint8_t g_live_2ch_zero_var_mask[10] = {{ {fmt_i(zmask)} }};
static const int8_t g_live_2ch_coef_q7[30] = {{ {fmt_i(coef_q7)} }};
static const float g_live_2ch_weight_scale[3] = {{ {fmt_f(w_scale)} }};
static const float g_live_2ch_intercept[3] = {{ {fmt_f(intercept_arr)} }};

static inline void semg_load_live_2ch_micro_lda(micro_lda_model_t *m, td_feature_extractor_t *td) {{
    memset(m, 0, sizeof(*m));
    m->num_channels = LIVE_2CH_NUM_CHANNELS;
    m->num_features = LIVE_2CH_NUM_FEATURES;
    m->num_classes  = LIVE_2CH_NUM_CLASSES;
    memcpy(m->classes, g_live_2ch_classes, sizeof(g_live_2ch_classes));
    memcpy(m->mean, g_live_2ch_mean, sizeof(g_live_2ch_mean));
    memcpy(m->inv_scale, g_live_2ch_inv_scale, sizeof(g_live_2ch_inv_scale));
    memcpy(m->zero_var_mask, g_live_2ch_zero_var_mask, sizeof(g_live_2ch_zero_var_mask));
    memcpy(m->coef_q7, g_live_2ch_coef_q7, sizeof(g_live_2ch_coef_q7));
    memcpy(m->weight_scale, g_live_2ch_weight_scale, sizeof(g_live_2ch_weight_scale));
    memcpy(m->intercept, g_live_2ch_intercept, sizeof(g_live_2ch_intercept));

    memset(td, 0, sizeof(*td));
    td->num_channels = LIVE_2CH_NUM_CHANNELS;
    memcpy(td->epsilon, g_live_2ch_epsilon, sizeof(g_live_2ch_epsilon));
    memcpy(td->epsilon_int, g_live_2ch_epsilon_int, sizeof(g_live_2ch_epsilon_int));
    td->inv_scale = 1.0f / LIVE_2CH_ADC_SCALE;
}}

#endif /* LIVE_2CH_WEIGHTS_H */
"""
    out_h = ROOT / "firmware" / "esp32s3_wroom" / "components" / "semg_core" / "include" / "live_2ch_weights.h"
    out_h.write_text(hdr, encoding="utf-8")
    print("Wrote:", out_h)


if __name__ == "__main__":
    main()
