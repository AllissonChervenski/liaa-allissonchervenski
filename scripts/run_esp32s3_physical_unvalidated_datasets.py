#!/usr/bin/env python3
"""Run physical ESP32-S3 HIL benchmarks for the 3 unvalidated datasets:
  1. NinaPro DB2 (S4, 12CH, 50 classes)
  2. NinaPro DB3 (S11, 12CH, 50 classes, amputees)
  3. Khushaba et al. (S1, 2CH, 10 classes)

Streams all 500 stratified test vectors per dataset across all 10 embedded
models (M01..M10) directly on the physical ESP32-S3-WROOM-1 via USB-Serial/JTAG
(/dev/ttyACM0), after flashing each dataset's firmware via UART0 (/dev/ttyACM1).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_ozdemir_quantization_and_channels import compute_evaluation_metrics  # noqa: E402
from scripts.run_qemu_cnn1d_benchmark import ESP32S3_ACTIVE_POWER_MW  # noqa: E402
from scripts.validate_esp32s3_hil import (  # noqa: E402
    HIL_CMD_PING,
    HIL_CMD_PUSH_SAMPLES,
    HIL_CMD_RESET,
    HIL_FLAG_BYPASS_FILTER,
    PosixSerialPort,
    encode_hil_frame,
    wait_for_tag,
)

IDF_EXPORT_SH = Path("/home/allisson/esp/esp-idf/export.sh")
IDF_FW_DIR = ROOT / "firmware" / "esp32s3_wroom"
VEC_DIR = ROOT / "reports" / "dtw_hybrid_benchmark"
OUT_JSON = ROOT / "reports" / "benchmarks" / "esp32s3_physical_unvalidated_datasets.json"
OUT_MD = ROOT / "reports" / "benchmarks" / "esp32s3_physical_unvalidated_datasets_report.md"

HEADER_MAGIC_DTWH = 0x44545748  # "DTWH"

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

DATASETS_CFG = [
    {
        "key": "ninapro_db2",
        "title": "NinaPro DB2 (S4, 12CH, 50 Classes)",
        "kconfig_symbol": "CONFIG_SEMG_DATASET_NINAPRO_12CH",
        "vec_bin": VEC_DIR / "test_vectors_ninapro.bin",
        "expected_channels": 12,
        "expected_classes": 50,
    },
    {
        "key": "ninapro_db3",
        "title": "NinaPro DB3 Amputees (S11, 12CH, 50 Classes)",
        "kconfig_symbol": "CONFIG_SEMG_DATASET_NINAPRO_DB3_12CH",
        "vec_bin": VEC_DIR / "test_vectors_ninapro_db3.bin",
        "expected_channels": 12,
        "expected_classes": 50,
    },
    {
        "key": "khushaba",
        "title": "Khushaba et al. (S1, 2CH, 10 Classes)",
        "kconfig_symbol": "CONFIG_SEMG_DATASET_KHUSHABA_2CH",
        "vec_bin": VEC_DIR / "test_vectors_khushaba.bin",
        "expected_channels": 2,
        "expected_classes": 10,
    },
]

ALL_TOPOLOGY_SYMBOLS = [
    "CONFIG_SEMG_DATASET_OZDEMIR_4CH",
    "CONFIG_SEMG_DATASET_NINAPRO_12CH",
    "CONFIG_SEMG_DATASET_NINAPRO_DB3_12CH",
    "CONFIG_SEMG_DATASET_KHUSHABA_2CH",
]


def set_sdkconfig_topology(active_symbol: str) -> None:
    """Update firmware/esp32s3_wroom/sdkconfig to select a single dataset topology."""
    sdk_path = IDF_FW_DIR / "sdkconfig"
    lines = sdk_path.read_text(encoding="utf-8").splitlines()
    new_lines: list[str] = []
    seen: set[str] = set()
    for line in lines:
        matched = False
        for sym in ALL_TOPOLOGY_SYMBOLS:
            if line.startswith(f"{sym}=") or line.startswith(f"# {sym} is not set"):
                seen.add(sym)
                if sym == active_symbol:
                    new_lines.append(f"{sym}=y")
                else:
                    new_lines.append(f"# {sym} is not set")
                matched = True
                break
        if not matched:
            new_lines.append(line)
    for sym in ALL_TOPOLOGY_SYMBOLS:
        if sym not in seen:
            if sym == active_symbol:
                new_lines.append(f"{sym}=y")
            else:
                new_lines.append(f"# {sym} is not set")
    sdk_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def build_and_flash(active_symbol: str, flash_port: str) -> None:
    """Build ESP32-S3 firmware for active_symbol and flash via flash_port."""
    set_sdkconfig_topology(active_symbol)
    cmd = (
        f"source {IDF_EXPORT_SH} >/dev/null 2>&1 && "
        f"cd {IDF_FW_DIR} && "
        f"idf.py build && "
        f"idf.py -p {flash_port} -b 460800 flash"
    )
    print(f"[BUILD+FLASH] {active_symbol} -> {flash_port}...")
    subprocess.run(["bash", "-c", cmd], check=True)
    time.sleep(1.5)


def load_test_vectors_bin(bin_path: Path) -> dict[str, Any]:
    """Parse DTWH binary test vector file into win_q16, labels, and M01..M10 host oracles."""
    raw = bin_path.read_bytes()
    magic, ds_code, n_ch, n_cls, n_aux, n_vec, inv_adc = struct.unpack_from("<IIIIIIf", raw, 0)
    if magic != HEADER_MAGIC_DTWH:
        raise ValueError(f"Invalid DTWH magic in {bin_path}: {hex(magic)}")

    offset = struct.calcsize("<IIIIIIf")
    win_q16 = np.zeros((n_vec, 400, n_ch), dtype=np.int16)
    labels = np.zeros(n_vec, dtype=np.int32)
    oracles = np.zeros((n_vec, 10), dtype=np.int32)

    rec_tail_bytes = (
        400 * n_ch * 1  # x_q
        + n_aux * 1     # aux_q
        + 40 * n_ch * 1 # env_q
        + n_aux * 4     # td_feat float32
    )
    for i in range(n_vec):
        labels[i] = struct.unpack_from("<i", raw, offset)[0]
        offset += 4
        oracles[i] = np.frombuffer(raw, dtype="<i4", count=10, offset=offset)
        offset += 40
        w_flat = np.frombuffer(raw, dtype="<i2", count=400 * n_ch, offset=offset)
        win_q16[i] = w_flat.reshape(400, n_ch)
        offset += 400 * n_ch * 2
        offset += rec_tail_bytes

    return {
        "dataset_code": ds_code,
        "num_channels": n_ch,
        "num_classes": n_cls,
        "num_vectors": n_vec,
        "inv_adc": inv_adc,
        "win_q16": win_q16,
        "labels": labels,
        "oracles": oracles,
    }


def benchmark_dataset_on_hardware(
    ds_cfg: dict[str, Any],
    hil_port: str,
    flash_port: str,
    max_windows: int | None = None,
) -> dict[str, Any]:
    """Flash dataset firmware and evaluate all 10 models on physical ESP32-S3."""
    build_and_flash(ds_cfg["kconfig_symbol"], flash_port)
    vecs = load_test_vectors_bin(ds_cfg["vec_bin"])
    n_vec = vecs["num_vectors"] if max_windows is None else min(max_windows, vecs["num_vectors"])
    n_ch = vecs["num_channels"]
    win_q16 = vecs["win_q16"][:n_vec]
    labels = vecs["labels"][:n_vec]
    oracles = vecs["oracles"][:n_vec]

    ser = PosixSerialPort(hil_port, baudrate=921600, timeout_s=4.0)
    try:
        ser.write(encode_hil_frame(HIL_CMD_PING))
        _, pong = wait_for_tag(ser, {"SEMG_PONG"}, timeout_s=4.0)
        if int(pong["channels"]) != ds_cfg["expected_channels"] or int(pong["classes"]) != ds_cfg["expected_classes"]:
            raise RuntimeError(f"Topology mismatch on board: {pong} vs expected {ds_cfg}")

        models_out: list[dict[str, Any]] = []
        for eng_id, mname in enumerate(MODEL_NAMES):
            t0 = time.time()
            y_pred: list[int] = []
            lats: list[float] = []
            ee_count = 0
            parity_matches = 0
            min_c0 = 1 << 30
            min_c1 = 1 << 30

            for i in range(n_vec):
                ser.write(encode_hil_frame(HIL_CMD_RESET, bytes([HIL_FLAG_BYPASS_FILTER, eng_id])))
                wait_for_tag(ser, {"SEMG_ACK"})
                for b in range(4):
                    blk = np.ascontiguousarray(win_q16[i, b * 100 : (b + 1) * 100], dtype="<i2")
                    pl = struct.pack("<HH", 100, n_ch) + blk.tobytes()
                    ser.write(encode_hil_frame(HIL_CMD_PUSH_SAMPLES, pl))
                    tag, resp = wait_for_tag(ser, {"SEMG_BUFFERED", "SEMG_DECISION"})
                    if tag == "SEMG_DECISION":
                        pred = int(resp["raw_pred"])
                        y_pred.append(pred)
                        if pred == int(oracles[i, eng_id]):
                            parity_matches += 1
                        lats.append(float(resp["us_c1"]))
                        ee_count += int(resp.get("ee", 0))
                        min_c0 = min(min_c0, int(resp["stack_c0_free"]))
                        min_c1 = min(min_c1, int(resp["stack_c1_free"]))

            y_pred_arr = np.array(y_pred, dtype=np.int64)
            y_true_arr = labels.astype(np.int64)
            acc, bal, f1 = compute_evaluation_metrics(y_true_arr, y_pred_arr)
            lats_arr = np.array(lats, dtype=np.float64)
            mean_us = float(np.mean(lats_arr))
            energy_mj = (ESP32S3_ACTIVE_POWER_MW * (mean_us / 1000.0)) / 1000.0
            elapsed_s = time.time() - t0

            row = {
                "id": f"M{eng_id + 1:02d}",
                "model": mname,
                "windows": n_vec,
                "parity_matches": parity_matches,
                "parity_pct": round(100.0 * parity_matches / n_vec, 2),
                "top1_pct": round(acc * 100.0, 2),
                "balanced_pct": round(bal * 100.0, 2),
                "macro_f1_pct": round(f1 * 100.0, 2),
                "latency_us": {
                    "mean": round(mean_us, 2),
                    "std": round(float(np.std(lats_arr)), 2),
                    "p50": round(float(np.percentile(lats_arr, 50)), 2),
                    "p95": round(float(np.percentile(lats_arr, 95)), 2),
                    "p99": round(float(np.percentile(lats_arr, 99)), 2),
                    "max": round(float(np.max(lats_arr)), 2),
                },
                "energy_mj": round(energy_mj, 5),
                "early_exit_pct": round(100.0 * ee_count / n_vec, 2),
                "stack_min_free_bytes": {
                    "core0_acq": min_c0,
                    "core1_inf": min_c1,
                },
                "elapsed_sec": round(elapsed_s, 2),
            }
            models_out.append(row)
            print(
                f"  [{ds_cfg['key']}] {row['id']} {mname:28s} | "
                f"Parity={parity_matches}/{n_vec} ({row['parity_pct']:.1f}%) | "
                f"Top1={row['top1_pct']:.2f}% | Lat={row['latency_us']['mean']:.1f} us | "
                f"SRAM={min_c0}/{min_c1} B ({elapsed_s:.1f}s)"
            )

        return {
            "dataset": ds_cfg["key"],
            "title": ds_cfg["title"],
            "channels": ds_cfg["expected_channels"],
            "classes": ds_cfg["expected_classes"],
            "pong": pong,
            "models": models_out,
        }
    finally:
        ser.close()


def generate_markdown_report(payload: dict[str, Any], out_path: Path) -> None:
    """Render consolidated Markdown report for physical ESP32-S3 validation of unvalidated datasets."""
    lines = [
        "# Benchmark no Hardware Físico ESP32-S3: Datasets Ainda Não Validados",
        "",
        "> **Dispositivo Físico:** ESP32-S3-WROOM-1 (Xtensa Dual-Core LX7 @ 240 MHz)",
        "> **Transporte HIL:** USB-Serial/JTAG (`/dev/ttyACM0` @ 921.600 bps) | **Flash:** UART0 (`/dev/ttyACM1`)",
        f"> **Data de Execução:** {payload['timestamp']}",
        "> **Escopo:** Validação em silício real dos 10 modelos embarcados (`M01`–`M10`) nos 3 datasets ainda não validados na placa (**NinaPro DB2**, **NinaPro DB3 Amputados** e **Khushaba**), complementando o benchmark populacional prévio de Ozdemir et al. (40 sujeitos).",
        "",
        "---",
        "",
    ]

    for ds in payload["datasets"]:
        lines.extend([
            f"## {ds['title']}",
            "",
            f"- **Canais:** {ds['channels']} | **Classes:** {ds['classes']} | **Janelas Estratificadas por Modelo:** {ds['models'][0]['windows']}",
            f"- **Total de Inferências em Silício:** **{sum(m['windows'] for m in ds['models']):,} inferências reais**",
            "",
            "| ID | Modelo | Paridade HW | Top-1 (%) | Macro-F1 (%) | Latência Média C1 (µs) | p99 (µs) | Energia (mJ) | SRAM Livre Mín (C0 / C1) | EE (%) |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for m in ds["models"]:
            ee_str = f"{m['early_exit_pct']:.1f}%" if m["id"] in {"M07", "M10"} else "—"
            lines.append(
                f"| `{m['id']}` | **{m['model']}** | **{m['parity_matches']}/{m['windows']} ({m['parity_pct']:.1f}%)** | "
                f"{m['top1_pct']:.2f}% | {m['macro_f1_pct']:.2f}% | "
                f"**{m['latency_us']['mean']:.2f} µs** | {m['latency_us']['p99']:.2f} µs | "
                f"{m['energy_mj']:.5f} | {m['stack_min_free_bytes']['core0_acq']} B / {m['stack_min_free_bytes']['core1_inf']} B | {ee_str} |"
            )
        lines.extend(["", "---", ""])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run physical ESP32-S3 HIL benchmark on unvalidated datasets.")
    parser.add_argument("--hil-port", default="/dev/ttyACM0")
    parser.add_argument("--flash-port", default="/dev/ttyACM1")
    parser.add_argument("--max-windows", type=int, default=None)
    args = parser.parse_args()

    t_start = time.time()
    results: list[dict[str, Any]] = []
    try:
        for ds_cfg in DATASETS_CFG:
            results.append(
                benchmark_dataset_on_hardware(
                    ds_cfg,
                    hil_port=args.hil_port,
                    flash_port=args.flash_port,
                    max_windows=args.max_windows,
                )
            )
    finally:
        # Restore default Ozdemir 4CH sdkconfig
        set_sdkconfig_topology("CONFIG_SEMG_DATASET_OZDEMIR_4CH")

    payload = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "target": "esp32s3-wroom",
        "hil_port": args.hil_port,
        "flash_port": args.flash_port,
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "datasets": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_markdown_report(payload, OUT_MD)
    print(f"\n[DONE] Saved {OUT_JSON} and {OUT_MD} in {payload['total_elapsed_sec']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
