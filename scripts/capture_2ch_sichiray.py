#!/usr/bin/env python3
"""Diagnose and capture 2-channel sEMG signals from ESP32-S3 (GPIO1 & GPIO2) via ADC_DMA.

Usage:
  1) 10-second signal diagnosis (RAW vs Envelope, DC offset, saturation, 60Hz noise):
     uv run python scripts/capture_2ch_sichiray.py --port /dev/ttyACM0 --diagnose

  2) Guided 3-class capture for prosthesis (0: Repouso, 1: Fechar Dedos, 2: Abrir Dedos):
     uv run python scripts/capture_2ch_sichiray.py --port /dev/ttyACM0 --record --reps 5
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import serial


GESTURES = [
    (0, "REPOUSO (Mão relaxada)"),
    (1, "FECHAR DEDOS (Grip)"),
    (2, "ABRIR DEDOS (Abdução)"),
]


def parse_adc_blk_line(line: str, num_channels: int = 2) -> np.ndarray | None:
    if not line.startswith("SEMG_ADC_BLK:"):
        return None
    hex_str = line[len("SEMG_ADC_BLK:") :].strip()
    if len(hex_str) != 4 * num_channels * 100:
        return None
    try:
        raw_bytes = bytes.fromhex(hex_str)
    except ValueError:
        return None
    # ESP32-S3 is little-endian; we packed big-endian nibbles per uint16
    vals = np.frombuffer(raw_bytes, dtype=">i2").astype(np.int16)
    return vals.reshape(-1, num_channels)


def run_diagnose(port: str, baud: int, seconds: float = 10.0) -> None:
    print(f"[DIAGNÓSTICO] Abrindo {port} @ {baud} bps por {seconds:.0f}s...")
    print("-> Mantenha os primeiros 5s em REPOUSO e nos últimos 5s faça uma CONTRAÇÃO FORTE (fechar/abrir).")
    blocks: list[np.ndarray] = []
    t_start = time.time()
    with serial.Serial(port, baudrate=baud, timeout=0.2) as ser:
        ser.reset_input_buffer()
        while time.time() - t_start < seconds:
            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
            blk = parse_adc_blk_line(raw_line, num_channels=2)
            if blk is not None:
                blocks.append(blk)

    if not blocks:
        print("[ERRO] Nenhum bloco SEMG_ADC_BLK recebido. Verifique se o firmware está em modo ADC_DMA.")
        sys.exit(1)

    sig = np.vstack(blocks)  # centered at 2048 -> raw = sig + 2048
    raw = sig + 2048
    mv = sig * (1650.0 / 2048.0)  # approximate mV relative to 1.65V
    n_samples = sig.shape[0]
    half = n_samples // 2

    print(f"\n[OK] Capturadas {n_samples} amostras (~{n_samples/2000.0:.2f} s @ 2000 Hz) em 2 canais:")
    # Apply digital Notch (60, 120, 180 Hz) + Bandpass (20-450 Hz) to inspect clean EMG underneath 60Hz hum
    try:
        from scipy import signal as sp_sig
        clean = sig.astype(np.float64)
        for f0 in (60.0, 120.0, 180.0):
            b, a = sp_sig.iirnotch(w0=f0, Q=25.0, fs=2000.0)
            clean = sp_sig.filtfilt(b, a, clean, axis=0)
        sos = sp_sig.butter(4, [20.0, 450.0], btype="bandpass", fs=2000.0, output="sos")
        clean = sp_sig.sosfiltfilt(sos, clean, axis=0)
    except Exception:
        clean = None

    for ch, gpio in [(0, "GPIO15"), (1, "GPIO16")]:
        rest_s = sig[:half, ch]
        act_s = sig[half:, ch]
        raw_min, raw_max = int(raw[:, ch].min()), int(raw[:, ch].max())
        skew_pos = float(np.percentile(act_s - np.median(rest_s), 95))
        skew_neg = float(np.percentile(act_s - np.median(rest_s), 5))
        mode_hint = "RAW (AC bipolar)" if abs(skew_neg) > 0.25 * max(abs(skew_pos), 1.0) else "ENVELOPE ou assimétrico"
        sat_flag = "SIM (SATURAÇÃO!)" if (raw_min <= 10 or raw_max >= 4085) else "Não (ok)"
        clean_msg = ""
        if clean is not None:
            c_rest = float(clean[:half, ch].std())
            c_act = float(clean[half:, ch].std())
            snr_ratio = c_act / max(c_rest, 1e-6)
            clean_msg = f" | Pós-Notch60Hz: Repouso std={c_rest:.1f}, Ativo std={c_act:.1f} (Razão={snr_ratio:.2f}x)"
        print(
            f"  Canal {ch} ({gpio}): raw=[{raw_min}..{raw_max}] | "
            f"Bruto std={sig[:, ch].std():.1f} | Saturação: {sat_flag} | {mode_hint}{clean_msg}"
        )


def run_record(port: str, baud: int, reps: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_sig: list[np.ndarray] = []
    all_lbl: list[np.ndarray] = []
    all_rep: list[np.ndarray] = []

    print(f"\n[COLETA GUIADA] {reps} repetições x 3 gestos (0: Repouso, 1: Fechar, 2: Abrir)")
    print("Cada etapa terá 2s de preparação + 4s de gravação. Pressione Ctrl+C para abortar.\n")
    time.sleep(1.5)

    with serial.Serial(port, baudrate=baud, timeout=0.2) as ser:
        for rep in range(1, reps + 1):
            print(f"=== REPETIÇÃO {rep}/{reps} ===")
            for gid, gname in GESTURES:
                print(f"  Prepare-se: {gname} em 2s...", flush=True)
                time.sleep(2.0)
                print(f"  >>> AGORA: {gname} (4s) <<<", flush=True)
                ser.reset_input_buffer()
                t0 = time.time()
                blocks: list[np.ndarray] = []
                while time.time() - t0 < 4.0:
                    raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
                    blk = parse_adc_blk_line(raw_line, num_channels=2)
                    if blk is not None:
                        blocks.append(blk)
                if not blocks:
                    print(f"  [AVISO] Sem dados em rep={rep}, gesto={gid}")
                    continue
                seg = np.vstack(blocks)
                all_sig.append(seg)
                all_lbl.append(np.full(len(seg), gid, dtype=np.int32))
                all_rep.append(np.full(len(seg), rep, dtype=np.int32))
                print(f"  [OK] {len(seg)} amostras gravadas.", flush=True)

    if not all_sig:
        print("[ERRO] Nenhuma amostra capturada.")
        sys.exit(1)

    signals = np.vstack(all_sig)
    labels = np.concatenate(all_lbl)
    reps_arr = np.concatenate(all_rep)
    np.savez_compressed(out_path, signals=signals, labels=labels, reps=reps_arr, fs=2000)
    print(f"\n[SUCESSO] Dataset salvo em: {out_path} | Shape={signals.shape}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("data/raw/live_2ch/subject_live.npz"))
    args = parser.parse_args()

    if args.diagnose:
        run_diagnose(args.port, args.baud)
    elif args.record:
        run_record(args.port, args.baud, args.reps, args.out)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
