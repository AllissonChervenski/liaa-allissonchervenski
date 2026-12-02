#!/usr/bin/env python3
"""Live terminal monitor for ESP32-S3 2CH 3-class sEMG predictions (0: Repouso, 1: Fechar, 2: Abrir)."""

from __future__ import annotations

import argparse
import json
import serial


NAMES = {0: "0: REPOUSO", 1: "1: FECHAR DEDOS", 2: "2: ABRIR DEDOS"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=921600)
    args = parser.parse_args()

    print(f"Conectado a {args.port} — execute Repouso / Fechar / Abrir (Ctrl+C para sair)...\n")
    with serial.Serial(args.port, baudrate=args.baud, timeout=0.5) as ser:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line.startswith("SEMG_DECISION:"):
                try:
                    data = json.loads(line[len("SEMG_DECISION:") :].strip())
                    v3 = int(data.get("vote3_pred", -1))
                    raw = int(data.get("raw_pred", -1))
                    lat = float(data.get("us_c1", 0.0))
                    m0 = float(data.get("mav0", 0.0))
                    m1 = float(data.get("mav1", 0.0))
                    label = NAMES.get(v3, f"Classe {v3}")
                    print(f"\r  >>> {label:18s} | raw={raw} | CH0={m0:5.1f} CH1={m1:5.1f} | lat={lat:5.1f} us   ", end="", flush=True)
                except Exception:
                    pass
            elif line.startswith("SEMG_READY:"):
                print("\n" + line)


if __name__ == "__main__":
    main()
