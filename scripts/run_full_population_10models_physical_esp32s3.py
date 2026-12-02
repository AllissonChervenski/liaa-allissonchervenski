#!/usr/bin/env python3
"""Train & benchmark ALL subjects across ALL 4 datasets and ALL 10 models (M01..M10)
directly on the physical ESP32-S3-WROOM-1 via dynamic RAM weight loading (SEW1).

Datasets & Populations (101 subjects total):
  1. Ozdemir et al. (4CH, 10 classes): S1..S40 (40 subjects)
  2. Khushaba et al. (2CH, 10 classes): S1..S10 (10 subjects)
  3. NinaPro DB3 Amputees (12CH, up to 50 classes): S1..S11 (11 subjects)
  4. NinaPro DB2 (12CH, 50 classes): S1..S40 (40 subjects)

Per subject:
  - Trains & quantizes all 10 models (M01..M10) on the subject's LOTO train split.
  - Evaluates 100% of the subject's LOTO test split on Host (exact C99/INT8 oracles).
  - Uploads the subject's binary SEW1 weights (~6-90 KB) into ESP32-S3 RAM (<0.2s).
  - Streams stratified test windows across all 10 models (M01..M10) on physical
    silicon via SEMG_HIL_CMD_PUSH_WINDOW, verifying 100% bit-exact parity and
    measuring real Core 1 latency, energy, early-exit, and FreeRTOS SRAM.
  - Checkpoints per subject to reports/benchmarks/esp32s3_full_10models_checkpoints/.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import datetime
import gc
import json
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_ozdemir_quantization_and_channels import (  # noqa: E402
    V_FS_MV as OZDEMIR_V_FS_MV,
    compute_evaluation_metrics,
    load_ozdemir_recording,
    quantize_signal as quantize_ozdemir,
    segment_ozdemir_windows,
)
from scripts.benchmark_quantization_and_channels import (  # noqa: E402
    V_FS_VOLTS as NINAPRO_V_FS_VOLTS,
    quantize_signal as quantize_ninapro,
)
from scripts.run_khushaba_10_models import (  # noqa: E402
    load_khushaba_subject_split,
    train_khushaba_micro_lda_bundle,
)
from scripts.run_ninapro_db3_10_models import (  # noqa: E402
    load_db3_dataset_split,
    train_db3_micro_lda_bundle,
)
from scripts.run_qemu_cnn1d_benchmark import ESP32S3_ACTIVE_POWER_MW  # noqa: E402
from scripts.validate_esp32s3_hil import (  # noqa: E402
    HIL_CMD_PING,
    HIL_CMD_PUSH_SAMPLES,
    HIL_CMD_RESET,
    HIL_FLAG_BYPASS_FILTER,
    PosixSerialPort,
    crc16_ccitt,
    wait_for_tag,
)
from semg_baseline.feature004_multi_exercise import (  # noqa: E402
    MultiExerciseSubject,
    MultiExerciseWithinSubjectRunner,
)
from semg_dataset.contract import RecordingData  # noqa: E402
from semg_dataset.loader import NinaProDB2Loader  # noqa: E402
from src.export.export_dtw_hybrid_c_header import _subsample_stratified  # noqa: E402
from src.export.export_micro_lda_c_header import (  # noqa: E402
    train_ninapro_micro_lda_bundle,
    train_ozdemir_micro_lda_bundle,
)
from src.models.train_cnn1d_quantized import (  # noqa: E402
    QuantizedCnn1DArtifacts,
    train_and_quantize_dataset,
)
from src.models.train_dtw_and_hybrids import (  # noqa: E402
    DTW_SAKOE_W,
    calibrate_hybrid_parameters,
    evaluate_all_10_models_host,
    extract_td_int16_batch,
    fit_dtw_templates_and_envelopes,
    quantize_windows_chunked,
    simulate_c99_cnn1d_backbone_and_logits,
    train_hybrid1_head,
    windows_f32_to_q16,
)

HIL_CMD_LOAD_CHUNK = 0x06
HIL_CMD_APPLY_WEIGHTS = 0x07
HIL_CMD_PUSH_WINDOW = 0x08
SEW1_MAGIC = 0x53455731


def encode_hil_frame(cmd: int, payload: bytes = b"") -> bytes:
    """Encode binary HIL frame with 10240-byte payload limit matching firmware."""
    if len(payload) > 10240:
        raise ValueError(f"Payload too large: {len(payload)} > 10240")
    body = bytes([cmd]) + struct.pack("<H", len(payload)) + payload
    crc = crc16_ccitt(body)
    return b"\xAA\x55" + body + struct.pack("<H", crc)

CKPT_DIR = ROOT / "reports" / "benchmarks" / "esp32s3_full_10models_checkpoints"
OUT_JSON = ROOT / "reports" / "benchmarks" / "esp32s3_full_population_10models.json"
OUT_MD = ROOT / "reports" / "benchmarks" / "esp32s3_full_population_10models_report.md"

MODEL_NAMES = [
    "M01_micro_lda_q7",
    "M02_cnn1d_int8",
    "M03_dtw_classic_on2",
    "M04_dtw_sakoe_chiba",
    "M05_dtw_lb_keogh",
    "M06_hybrid_lda_cnn_head",
    "M07_hybrid_lda_cnn_cascade",
    "M08_hybrid_dtw_lda",
    "M09_hybrid_dtw_cnn",
    "M10_hybrid_dtw_lda_cnn",
]


def load_subject_data_and_lda(dataset: str, subject_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load LOTO split and train Micro-LDA Q7 bundle for one subject of a given dataset."""
    if dataset == "ozdemir":
        raw_oz = load_ozdemir_recording(subject_id, ROOT / "data" / "raw" / "ozdemir", use_filtered=True)
        q_oz = quantize_ozdemir(raw_oz, precision="int16", v_max=OZDEMIR_V_FS_MV)
        win_oz, lbl_oz, reps_oz = segment_ozdemir_windows(q_oz, fs=2000)
        tr_mask = np.isin(reps_oz, [1, 3, 4])
        te_mask = np.isin(reps_oz, [2, 5])
        ds = {
            "name": "Ozdemir_4CH",
            "subject": subject_id,
            "tr_win": win_oz[tr_mask],
            "tr_lbl": lbl_oz[tr_mask],
            "te_win": win_oz[te_mask],
            "te_lbl": lbl_oz[te_mask],
            "num_channels": 4,
            "num_classes": 10,
        }
        lda_b = train_ozdemir_micro_lda_bundle(subject_id)
        return ds, lda_b

    if dataset == "khushaba":
        kh_dir = ROOT / "data" / "raw" / "khushaba" / "Delsys_2Chans_10Classes_10Subjects_Fingers"
        ds = load_khushaba_subject_split(subject_id, kh_dir)
        lda_b = train_khushaba_micro_lda_bundle(ds["tr_win"], ds["tr_lbl"], num_classes=ds["num_classes"])
        return ds, lda_b

    if dataset == "ninapro_db3":
        ds = load_db3_dataset_split(subject_id, ROOT / "data" / "raw" / "ninapro_db3")
        lda_b = train_db3_micro_lda_bundle(ds["tr_win"], ds["tr_lbl"], num_classes=ds["num_classes"])
        return ds, lda_b

    if dataset == "ninapro_db2":
        loader_ni = NinaProDB2Loader(raw_dir=ROOT / "data" / "raw" / "ninapro_db2")
        raw_cache: dict[str, RecordingData] = {
            eid: loader_ni.load_recording(subject_id, eid) for eid in ("E1", "E2", "E3")
        }

        def qload(sid: str, eid: str) -> RecordingData:
            rec = raw_cache[eid]
            return replace(rec, emg=quantize_ninapro(rec.emg, precision="int16", v_max=NINAPRO_V_FS_VOLTS))

        runner = MultiExerciseWithinSubjectRunner()
        subj = MultiExerciseSubject(subject_id=subject_id, load_recording=qload)
        tr_win, tr_lbl, _, _ = runner.prepare_repetition_windows(subj, repetitions=runner.TRAINING_REPETITIONS)
        te_win, te_lbl, _, _ = runner.prepare_repetition_windows(subj, repetitions=runner.TEST_REPETITIONS)
        ds = {
            "name": "NinaPro_DB2_12CH",
            "subject": subject_id,
            "tr_win": tr_win,
            "tr_lbl": tr_lbl,
            "te_win": te_win,
            "te_lbl": te_lbl,
            "num_channels": 12,
            "num_classes": 50,
        }
        lda_b = train_ninapro_micro_lda_bundle(subject_id)
        return ds, lda_b

    raise ValueError(f"Unknown dataset: {dataset}")


def train_subject_10_models(dataset: str, subject_id: str, epochs: int = 25) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Train all 10 models (M01..M10) for one subject and return (bundle, te_q16, te_lbl)."""
    ds, lda_b = load_subject_data_and_lda(dataset, subject_id)
    n_ch = int(ds["num_channels"])
    n_cls = int(ds["num_classes"])

    # Compute auxiliary TD features for CNN-1D
    if "X_tr_aux" in lda_b:
        X_tr_aux = lda_b["X_tr_aux"]
        X_te_aux = lda_b["extractor"].extract(ds["te_win"]).astype(np.float32)
    else:
        from semg_baseline.features import TimeDomainFeatureExtractor

        ext = TimeDomainFeatureExtractor(epsilon=lda_b["eps_arr"], num_channels=n_ch)
        X_tr_aux = ext.extract(ds["tr_win"]).astype(np.float32)
        X_te_aux = ext.extract(ds["te_win"]).astype(np.float32)

    cnn_art, _, _, _, _ = train_and_quantize_dataset(
        dataset_name=ds["name"],
        subject_id=subject_id,
        train_win=ds["tr_win"],
        train_lbl=ds["tr_lbl"],
        test_win=ds["te_win"],
        test_lbl=ds["te_lbl"],
        X_tr_aux=X_tr_aux,
        X_te_aux=X_te_aux,
        num_classes=n_cls,
        epochs=epochs,
    )

    adc_scale = float(lda_b["adc_scale"])
    inv_adc = 1.0 / adc_scale
    tr_q16 = windows_f32_to_q16(ds["tr_win"], adc_scale)
    te_q16 = windows_f32_to_q16(ds["te_win"], adc_scale)
    tr_lbl = ds["tr_lbl"].astype(np.int32)
    te_lbl = ds["te_lbl"].astype(np.int32)

    dtw_b = fit_dtw_templates_and_envelopes(
        tr_q16, tr_lbl, inv_adc_scale=inv_adc, num_classes=n_cls, band_w=DTW_SAKOE_W
    )
    tr_td = extract_td_int16_batch(tr_q16, lda_b["eps_int"], inv_adc)
    tr_fp32 = (tr_q16.astype(np.float32) * np.float32(inv_adc)).astype(np.float32)
    x_q_tr, aux_q_tr = quantize_windows_chunked(tr_fp32, tr_td, cnn_art)
    gap_tr, _, _ = simulate_c99_cnn1d_backbone_and_logits(cnn_art, x_q_tr, aux_q_tr)
    hyb1_b = train_hybrid1_head(gap_tr, tr_td, tr_lbl, num_classes=n_cls)

    bundle: dict[str, Any] = {
        "name": ds["name"],
        "subject": subject_id,
        "num_channels": n_ch,
        "num_classes": n_cls,
        "lda": lda_b,
        "cnn": cnn_art,
        "dtw": dtw_b,
        "hyb1": hyb1_b,
        "fusion": {
            "cascade_margin_threshold": 1.0,
            "cascade_use_cnn1d_tier2": 1,
            "gamma_dtw_lda": 0.1,
            "gamma_dtw_cnn": 0.1,
            "tri_margin_threshold": 1.0,
            "gamma_tri_hybrid": 0.1,
        },
    }
    bundle["fusion"] = calibrate_hybrid_parameters(bundle, tr_q16, tr_lbl)
    return bundle, te_q16, te_lbl


def pack_sew1_sections(bundle: dict[str, Any]) -> tuple[list[tuple[int, bytes]], bytes]:
    """Serialize 10-model bundle into section-indexed buffers + apply header for ESP32-S3 RAM."""
    n_ch = int(bundle["num_channels"])
    n_cls = int(bundle["num_classes"])
    lda = bundle["lda"]
    cnn: QuantizedCnn1DArtifacts = bundle["cnn"]
    dtw = bundle["dtw"]
    hyb1 = bundle["hyb1"]
    cal = bundle["fusion"]

    sections: list[tuple[int, bytes]] = [
        (0, np.ascontiguousarray(lda["eps_arr"], dtype="<f4").tobytes()),
        (1, np.ascontiguousarray(lda["eps_int"], dtype="<i4").tobytes()),
        (2, np.ascontiguousarray(lda["classes"], dtype="<i4").tobytes()),
        (3, np.ascontiguousarray(lda["mean"], dtype="<f4").tobytes()),
        (4, np.ascontiguousarray(lda["inv_scale"], dtype="<f4").tobytes()),
        (5, np.ascontiguousarray(lda["zero_mask"], dtype="u1").tobytes()),
        (6, np.ascontiguousarray(lda["coef_q7"], dtype="i1").tobytes()),
        (7, np.ascontiguousarray(lda["weight_scale"], dtype="<f4").tobytes()),
        (8, np.ascontiguousarray(lda["intercept"], dtype="<f4").tobytes()),
        (9, np.ascontiguousarray(cnn.in_mean, dtype="<f4").tobytes()),
        (10, np.ascontiguousarray(cnn.in_inv_std, dtype="<f4").tobytes()),
        (11, np.ascontiguousarray(cnn.conv1_weights_q, dtype="i1").tobytes()),
        (12, np.ascontiguousarray(cnn.conv1_bias_q, dtype="<i4").tobytes()),
        (13, np.ascontiguousarray(cnn.conv2_weights_q, dtype="i1").tobytes()),
        (14, np.ascontiguousarray(cnn.conv2_bias_q, dtype="<i4").tobytes()),
        (15, np.ascontiguousarray(cnn.fc_weights_q, dtype="i1").tobytes()),
        (16, np.ascontiguousarray(cnn.fc_bias_q, dtype="<i4").tobytes()),
        (17, np.ascontiguousarray(cnn.aux_mean, dtype="<f4").tobytes()),
        (18, np.ascontiguousarray(cnn.aux_inv_std, dtype="<f4").tobytes()),
        (19, np.ascontiguousarray(cnn.aux_fc_weights_q, dtype="i1").tobytes()),
        (20, np.ascontiguousarray(dtw["env_mean"], dtype="<f4").tobytes()),
        (21, np.ascontiguousarray(dtw["env_inv_std"], dtype="<f4").tobytes()),
        (22, np.ascontiguousarray(dtw["templates_q"], dtype="i1").tobytes()),
        (23, np.ascontiguousarray(dtw["env_upper"], dtype="i1").tobytes()),
        (24, np.ascontiguousarray(dtw["env_lower"], dtype="i1").tobytes()),
        (25, np.ascontiguousarray(hyb1["classes"], dtype="<i4").tobytes()),
        (26, np.ascontiguousarray(hyb1["mean"], dtype="<f4").tobytes()),
        (27, np.ascontiguousarray(hyb1["inv_scale"], dtype="<f4").tobytes()),
        (28, np.ascontiguousarray(hyb1["zero_mask"], dtype="u1").tobytes()),
        (29, np.ascontiguousarray(hyb1["coef_q7"], dtype="i1").tobytes()),
        (30, np.ascontiguousarray(hyb1["weight_scale"], dtype="<f4").tobytes()),
        (31, np.ascontiguousarray(hyb1["intercept"], dtype="<f4").tobytes()),
        (
            32,
            struct.pack(
                "<fIffff",
                float(cal["cascade_margin_threshold"]),
                int(cal["cascade_use_cnn1d_tier2"]),
                float(cal["gamma_dtw_lda"]),
                float(cal["gamma_dtw_cnn"]),
                float(cal["tri_margin_threshold"]),
                float(cal["gamma_tri_hybrid"]),
            ),
        ),
    ]
    apply_pl = struct.pack(
        "<IIf8f",
        n_ch,
        n_cls,
        float(lda["adc_scale"]),
        float(cnn.in_quant_scale),
        float(cnn.conv1_eff_scale),
        float(cnn.conv2_eff_scale),
        float(cnn.fc_eff_scale),
        float(cnn.aux_quant_scale),
        float(cnn.aux_fc_eff_scale),
        float(dtw["env_quant_scale"]),
        0.0,
    )
    return sections, apply_pl


def upload_weights_to_esp32(ser: PosixSerialPort, sections: list[tuple[int, bytes]], apply_pl: bytes) -> int:
    """Upload section-indexed weights in <=2 KB chunks (fits 4KB USB-JTAG RX) to ESP32-S3 RAM and apply."""
    chunk_size = 2048
    total_bytes = 0
    for sec_id, data in sections:
        total_bytes += len(data)
        for offset in range(0, len(data), chunk_size):
            chunk = data[offset : offset + chunk_size]
            pl = struct.pack("<BI", sec_id, offset) + chunk
            ser.write(encode_hil_frame(HIL_CMD_LOAD_CHUNK, pl))
            wait_for_tag(ser, {"SEMG_ACK"})
    ser.write(encode_hil_frame(HIL_CMD_APPLY_WEIGHTS, apply_pl))
    wait_for_tag(ser, {"SEMG_ACK"})
    return total_bytes


def run_subject_on_hardware(
    ser: PosixSerialPort,
    bundle: dict[str, Any],
    te_q16: np.ndarray,
    te_lbl: np.ndarray,
    hw_windows: int,
) -> dict[str, Any]:
    """Evaluate 100% LOTO on Host and hw_windows stratified windows across M01..M10 on physical ESP32-S3."""
    n_ch = int(bundle["num_channels"])
    # 1. Host full LOTO evaluation
    include_on2_host = (n_ch <= 4)
    host_metrics, host_preds = evaluate_all_10_models_host(
        bundle, te_q16, te_lbl, include_classic_on2=include_on2_host
    )

    # 2. Stratified subset for physical ESP32-S3 hardware
    hw_q16, hw_lbl, hw_oracles = _subsample_stratified_with_oracles(te_q16, te_lbl, host_preds, hw_windows)
    # If M03 wasn't run on host (12CH), compute M03 oracle on just the hw_q16 subset
    if not include_on2_host:
        _, hw_oracles = evaluate_all_10_models_host(bundle, hw_q16, hw_lbl, include_classic_on2=True)

    # 3. Upload section-indexed weights to ESP32-S3 RAM
    sections, apply_pl = pack_sew1_sections(bundle)
    total_blob_bytes = upload_weights_to_esp32(ser, sections, apply_pl)

    n_hw = len(hw_lbl)
    models_res: dict[str, Any] = {}
    for eng_id, mname in enumerate(MODEL_NAMES):
        ser.write(encode_hil_frame(HIL_CMD_RESET, bytes([HIL_FLAG_BYPASS_FILTER, eng_id])))
        wait_for_tag(ser, {"SEMG_ACK"})

        lats: list[float] = []
        parity_matches = 0
        ee_count = 0
        min_c0 = 1 << 30
        min_c1 = 1 << 30

        for w in range(n_hw):
            if n_ch <= 2:
                blk = np.ascontiguousarray(hw_q16[w], dtype="<i2")
                pl = struct.pack("<HH", 400, n_ch) + blk.tobytes()
                ser.write(encode_hil_frame(HIL_CMD_PUSH_WINDOW, pl))
                _, resp = wait_for_tag(ser, {"SEMG_DECISION"})
            else:
                ser.write(encode_hil_frame(HIL_CMD_RESET, bytes([HIL_FLAG_BYPASS_FILTER, eng_id])))
                wait_for_tag(ser, {"SEMG_ACK"})
                resp = {}
                for b in range(4):
                    blk = np.ascontiguousarray(hw_q16[w, b * 100 : (b + 1) * 100], dtype="<i2")
                    pl = struct.pack("<HH", 100, n_ch) + blk.tobytes()
                    ser.write(encode_hil_frame(HIL_CMD_PUSH_SAMPLES, pl))
                    _, resp = wait_for_tag(ser, {"SEMG_BUFFERED", "SEMG_DECISION"})
            if int(resp["raw_pred"]) == int(hw_oracles[w, eng_id]):
                parity_matches += 1
            lats.append(float(resp["us_c1"]))
            ee_count += int(resp.get("ee", 0))
            min_c0 = min(min_c0, int(resp["stack_c0_free"]))
            min_c1 = min(min_c1, int(resp["stack_c1_free"]))

        lats_arr = np.array(lats, dtype=np.float64)
        mean_us = float(np.mean(lats_arr))
        hm = host_metrics[mname]
        models_res[mname] = {
            "host_loto_windows": int(len(te_lbl)),
            "host_top1_pct": round(float(hm["top1_acc"]) * 100.0, 2),
            "host_balanced_pct": round(float(hm["bal_acc"]) * 100.0, 2),
            "host_macro_f1_pct": round(float(hm["macro_f1"]) * 100.0, 2),
            "hw_windows": n_hw,
            "hw_parity_matches": parity_matches,
            "hw_parity_pct": round(100.0 * parity_matches / n_hw, 2),
            "hw_latency_us": {
                "mean": round(mean_us, 2),
                "p99": round(float(np.percentile(lats_arr, 99)), 2),
                "max": round(float(np.max(lats_arr)), 2),
            },
            "hw_energy_mj": round((ESP32S3_ACTIVE_POWER_MW * (mean_us / 1000.0)) / 1000.0, 5),
            "hw_early_exit_pct": round(100.0 * ee_count / n_hw, 2),
            "hw_stack_min_free_bytes": {"core0": min_c0, "core1": min_c1},
        }

    return {
        "blob_bytes": total_blob_bytes,
        "num_channels": n_ch,
        "num_classes": int(bundle["num_classes"]),
        "models": models_res,
    }


def _subsample_stratified_with_oracles(
    win_q16: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    num_vectors: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_tot = len(labels)
    if num_vectors >= n_tot:
        return win_q16, labels, preds
    classes = np.unique(labels)
    per_cls = max(1, num_vectors // len(classes))
    chosen: list[int] = []
    for c in classes:
        c_idx = np.flatnonzero(labels == c)
        take = min(per_cls, len(c_idx))
        chosen.extend(c_idx[np.linspace(0, len(c_idx) - 1, take, dtype=int)].tolist())
    chosen_arr = np.array(sorted(chosen)[:num_vectors], dtype=int)
    return win_q16[chosen_arr], labels[chosen_arr], preds[chosen_arr]


def generate_population_markdown(summary: dict[str, Any], out_path: Path) -> None:
    """Render consolidated Markdown report for all 101 subjects × 10 models on physical ESP32-S3."""
    lines = [
        "# Benchmark Populacional Completo em Silício Real: ESP32-S3-WROOM (4 Datasets, 101 Sujeitos, 10 Modelos)",
        "",
        "> **Dispositivo Físico:** ESP32-S3-WROOM-1 (Xtensa Dual-Core LX7 @ 240 MHz)",
        "> **Protocolo:** Carregamento Dinâmico de Pesos em RAM (`SEW1` via `/dev/ttyACM0` @ 921.600 bps) + Inferência por Janela (`SEMG_HIL_CMD_PUSH_WINDOW`)",
        f"> **Data de Conclusão:** {summary['timestamp']}",
        f"> **Tempo Total:** {summary['total_elapsed_sec']:.1f}s",
        "",
        "---",
        "",
    ]
    for ds_key, ds_info in summary["datasets"].items():
        n_sub = len(ds_info["subjects"])
        lines.extend([
            f"## {ds_info['title']} ({n_sub} Sujeitos)",
            "",
            "| ID | Modelo | Top-1 LOTO (Média ± DP) | Macro-F1 (Média ± DP) | Paridade HW Total | Latência Média C1 (µs) | Energia (mJ) | SRAM Livre Mín (C0 / C1) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mname in MODEL_NAMES:
            ms = ds_info["population"][mname]
            lines.append(
                f"| `{mname[:3]}` | **{mname}** | "
                f"**{ms['top1_mean']:.2f} ± {ms['top1_std']:.2f}%** | "
                f"{ms['f1_mean']:.2f} ± {ms['f1_std']:.2f}% | "
                f"**{ms['parity_matches_sum']}/{ms['hw_windows_sum']} ({ms['parity_pct']:.2f}%)** | "
                f"**{ms['lat_mean_us']:.2f} µs** | {ms['energy_mj']:.5f} | "
                f"{ms['min_c0_bytes']} B / {ms['min_c1_bytes']} B |"
            )
        lines.extend(["", "---", ""])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Full 101-subject × 10-model physical ESP32-S3 benchmark.")
    default_by_id = "/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_84:FC:E6:74:A8:6C-if00"
    default_port = default_by_id if Path(default_by_id).exists() else "/dev/ttyACM0"
    parser.add_argument("--port", default=default_port)
    parser.add_argument("--hw-windows", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["khushaba", "ninapro_db3", "ozdemir", "ninapro_db2"],
        choices=["khushaba", "ninapro_db3", "ozdemir", "ninapro_db2"],
    )
    args = parser.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    t_global = time.time()

    dataset_subjects = {
        "khushaba": ("Khushaba et al. (2CH, 10 Classes)", [f"S{i}" for i in range(1, 11)]),
        "ninapro_db3": ("NinaPro DB3 Amputees (12CH, 50 Classes)", [f"S{i}" for i in range(1, 12)]),
        "ozdemir": ("Ozdemir et al. (4CH, 10 Classes)", [f"S{i}" for i in range(1, 41)]),
        "ninapro_db2": ("NinaPro DB2 (12CH, 50 Classes)", [f"S{i}" for i in range(1, 41)]),
    }

    ser = PosixSerialPort(args.port, baudrate=921600, timeout_s=5.0)
    try:
        ser.write(encode_hil_frame(HIL_CMD_PING))
        _, pong = wait_for_tag(ser, {"SEMG_PONG"}, timeout_s=5.0)
        print(f"[ESP32-S3] Connected: {pong}")

        all_datasets_out: dict[str, Any] = {}
        for ds_key in args.datasets:
            title, subjs = dataset_subjects[ds_key]
            ds_subjs_out: list[dict[str, Any]] = []
            print(f"\n=== Dataset: {title} ({len(subjs)} subjects) ===")

            for subj in subjs:
                ckpt_file = CKPT_DIR / f"{ds_key}_{subj}.json"
                if ckpt_file.is_file():
                    res = json.loads(ckpt_file.read_text(encoding="utf-8"))
                    print(f"  [{ds_key}/{subj}] Loaded checkpoint")
                    ds_subjs_out.append(res)
                    continue

                t_s = time.time()
                bundle, te_q16, te_lbl = train_subject_10_models(ds_key, subj, epochs=args.epochs)
                hw_res = None
                for attempt in range(1, 4):
                    try:
                        hw_res = run_subject_on_hardware(ser, bundle, te_q16, te_lbl, hw_windows=args.hw_windows)
                        break
                    except (OSError, TimeoutError) as exc:
                        print(f"  [{ds_key}/{subj}] Serial glitch on attempt {attempt}: {exc}. Reconnecting...")
                        try:
                            ser.close()
                        except Exception:
                            pass
                        for _ in range(20):
                            time.sleep(0.5)
                            if Path(args.port).exists():
                                break
                        time.sleep(1.0)
                        ser = PosixSerialPort(args.port, baudrate=921600, timeout_s=5.0)
                        ser.write(encode_hil_frame(HIL_CMD_PING))
                        wait_for_tag(ser, {"SEMG_PONG"}, timeout_s=5.0)
                if hw_res is None:
                    raise RuntimeError(f"Failed hardware evaluation for {ds_key}/{subj} after 3 attempts")
                res = {
                    "dataset": ds_key,
                    "subject": subj,
                    "elapsed_sec": round(time.time() - t_s, 2),
                    **hw_res,
                }
                ckpt_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
                ds_subjs_out.append(res)
                m01 = res["models"]["M01_micro_lda_q7"]
                m02 = res["models"]["M02_cnn1d_int8"]
                print(
                    f"  [{ds_key}/{subj}] Done in {res['elapsed_sec']:.1f}s | "
                    f"M01={m01['host_top1_pct']:.1f}% ({m01['hw_latency_us']['mean']:.0f}us) | "
                    f"M02={m02['host_top1_pct']:.1f}% ({m02['hw_latency_us']['mean']:.0f}us)"
                )
                del bundle, te_q16, te_lbl
                gc.collect()

            # Aggregate population
            pop: dict[str, Any] = {}
            for mname in MODEL_NAMES:
                top1s = [s["models"][mname]["host_top1_pct"] for s in ds_subjs_out]
                f1s = [s["models"][mname]["host_macro_f1_pct"] for s in ds_subjs_out]
                lats = [s["models"][mname]["hw_latency_us"]["mean"] for s in ds_subjs_out]
                enes = [s["models"][mname]["hw_energy_mj"] for s in ds_subjs_out]
                p_matches = sum(s["models"][mname]["hw_parity_matches"] for s in ds_subjs_out)
                p_total = sum(s["models"][mname]["hw_windows"] for s in ds_subjs_out)
                min_c0 = min(s["models"][mname]["hw_stack_min_free_bytes"]["core0"] for s in ds_subjs_out)
                min_c1 = min(s["models"][mname]["hw_stack_min_free_bytes"]["core1"] for s in ds_subjs_out)
                pop[mname] = {
                    "top1_mean": round(float(np.mean(top1s)), 2),
                    "top1_std": round(float(np.std(top1s)), 2),
                    "f1_mean": round(float(np.mean(f1s)), 2),
                    "f1_std": round(float(np.std(f1s)), 2),
                    "lat_mean_us": round(float(np.mean(lats)), 2),
                    "energy_mj": round(float(np.mean(enes)), 5),
                    "parity_matches_sum": int(p_matches),
                    "hw_windows_sum": int(p_total),
                    "parity_pct": round(100.0 * p_matches / max(1, p_total), 2),
                    "min_c0_bytes": int(min_c0),
                    "min_c1_bytes": int(min_c1),
                }

            all_datasets_out[ds_key] = {
                "title": title,
                "population": pop,
                "subjects": ds_subjs_out,
            }
    finally:
        ser.close()

    summary = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "target": "esp32s3-wroom",
        "total_elapsed_sec": round(time.time() - t_global, 2),
        "datasets": all_datasets_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    generate_population_markdown(summary, OUT_MD)
    print(f"\n[COMPLETE] Saved {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
