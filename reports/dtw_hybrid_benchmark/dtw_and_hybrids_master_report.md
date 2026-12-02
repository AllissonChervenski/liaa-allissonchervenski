# Relatório Master Comparativo: DTW Assintoticamente Otimizado vs. Micro-LDA vs. CNN-1D vs. Híbridos (Host, QEMU & ESP32-S3)

> **Escopo Experimental:** Validação completa da proposta de mestrado (*Otimização Assintótica do DTW: Clássico $\mathcal{O}(N^2)$, Sakoe-Chiba $\mathcal{O}(w\cdot N)$, `LB_Keogh` $\mathcal{O}(N)$*) confrontada diretamente com os baselines congelados (`Micro-LDA Q7`, `CNN-1D INT8`) e 5 arquiteturas híbridas (`LDA+CNN H1/H2`, `DTW+LDA`, `DTW+CNN`, `Tri-Híbrido DTW+LDA+CNN`) nos datasets **Ozdemir et al. (4CH, 10 classes)** e **NinaPro DB2 (12CH, 50 classes)**.
> **Timestamp:** 2026-11-19 02:27:22 -03

---

## 1. Resumo Executivo e Veredito das 10 Arquiteturas

- **Compilação C99 Strict (`-std=c99 -O3 -Wall -Wextra -Werror`):** Zero warnings em QEMU (`esp32s3`, `esp32`) e no projeto nativo **ESP-IDF v5.3.2** (`semg_esp32s3.bin` = `240,512` bytes).
- **Paridade Numérica Host ↔ QEMU (`ESP32-S3`):** **100,00%** em todos os 10 modelos (`M01`–`M10`) com `env_max_diff = 0` (bit-exato).
- **Status Hardware Físico (`/dev/ttyACM0`):** `PHYSICAL_ESP32S3_HIL`.

---

## 2. Benchmark Consolidado: Acurácia (Split LOTO Completo), Latência QEMU (`esp32s3` @ 240 MHz), Memória, Energia, IRC e IEE

### 2.1. Dataset Ozdemir et al. (Sujeito S1, 4 Canais, 10 Classes — 2.340 Janelas LOTO / 500 Janelas QEMU)

| ID | Arquitetura / Modelo | Acurácia Host LOTO | Macro-F1 Host | Paridade QEMU | Ciclos `CCOUNT` Médios | Latência QEMU (ms) | Flash ROM (Pesos) | SRAM Runtime | Energia (mJ) | **IRC** | **IEE** | Extra (`EE` / `Poda LB`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M01` | **M01_micro_lda_q7** | **81.20%** | 81.28% | 100.0% | `327` | **0.0014** | 200 B | 6.60 KB | 0.00020 | 595,719.7 | 4,894,894.0 | — |
| `M02` | **M02_cnn1d_int8** | **80.81%** | 80.24% | 100.0% | `42,599` | **0.1775** | 3,066 B | 11.21 KB | 0.02636 | 4,552.9 | 29,210.4 | — |
| `M03` | **M03_dtw_classic_on2** | **68.12%** | 67.43% | 100.0% | `39,195` | **0.1633** | 1,600 B | 12.85 KB | 0.02425 | 4,171.1 | 25,329.8 | — |
| `M04` | **M04_dtw_sakoe_chiba** | **67.73%** | 67.08% | 100.0% | `10,875` | **0.0453** | 1,600 B | 6.91 KB | 0.00673 | 14,948.2 | 119,909.8 | — |
| `M05` | **M05_dtw_lb_keogh** | **67.73%** | 67.08% | 100.0% | `2,564` | **0.0107** | 4,800 B | 7.11 KB | 0.00159 | 63,392.6 | 501,116.9 | Poda LB=84.7% |
| `M06` | **M06_hybrid_lda_cnn_head** | **81.79%** | 82.22% | 100.0% | `42,884` | **0.1787** | 3,306 B | 11.54 KB | 0.02653 | 4,577.6 | 29,020.4 | — |
| `M07` | **M07_hybrid_lda_cnn_cascade** | **81.79%** | 82.22% | 100.0% | `18,329` | **0.0764** | 3,266 B | 11.21 KB | 0.01134 | 10,710.1 | 68,713.1 | EE=57.6% |
| `M08` | **M08_hybrid_dtw_lda** | **81.32%** | 81.41% | 100.0% | `5,953` | **0.0248** | 1,800 B | 6.91 KB | 0.00368 | 32,788.3 | 263,016.5 | Top-M DP=5 |
| `M09` | **M09_hybrid_dtw_cnn** | **81.79%** | 81.37% | 100.0% | `48,105` | **0.2004** | 4,666 B | 11.52 KB | 0.02976 | 4,080.8 | 25,889.4 | Top-M DP=5 |
| `M10` | **M10_hybrid_dtw_lda_cnn** | **82.78%** | 83.15% | 100.0% | `23,009` | **0.0959** | 8,506 B | 11.72 KB | 0.01424 | 8,634.3 | 54,394.1 | EE=49.2% |

### 2.2. Dataset NinaPro DB2 (Sujeito S4, 12 Canais, 50 Classes — 15.824 Janelas LOTO / 500 Janelas QEMU)

| ID | Arquitetura / Modelo | Acurácia Host LOTO | Macro-F1 Host | Paridade QEMU | Ciclos `CCOUNT` Médios | Latência QEMU (ms) | Flash ROM (Pesos) | SRAM Runtime | Energia (mJ) | **IRC** | **IEE** | Extra (`EE` / `Poda LB`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M01` | **M01_micro_lda_q7** | **47.02%** | 48.34% | 100.0% | `1,170` | **0.0049** | 3,000 B | 22.20 KB | 0.00072 | 482,193.4 | 2,411,769.9 | — |
| `M02` | **M02_cnn1d_int8** | **59.21%** | 52.68% | 100.0% | `83,271` | **0.3470** | 7,922 B | 26.81 KB | 0.05152 | 8,532.3 | 40,227.2 | — |
| `M03` | **M03_dtw_classic_on2** | **43.63%** | 25.51% | 100.0% | `299,939` | **1.2497** | 24,000 B | 28.45 KB | 0.18559 | 1,745.5 | 8,083.8 | — |
| `M04` | **M04_dtw_sakoe_chiba** | **43.63%** | 25.51% | 100.0% | `75,893` | **0.3162** | 24,000 B | 22.51 KB | 0.04696 | 6,898.6 | 34,351.0 | — |
| `M05` | **M05_dtw_lb_keogh** | **43.63%** | 25.51% | 100.0% | `15,029` | **0.0626** | 72,000 B | 22.71 KB | 0.00930 | 34,837.0 | 172,975.9 | Poda LB=95.0% |
| `M06` | **M06_hybrid_lda_cnn_head** | **48.08%** | 48.67% | 100.0% | `83,164` | **0.3465** | 9,122 B | 27.14 KB | 0.05146 | 6,937.5 | 32,587.0 | — |
| `M07` | **M07_hybrid_lda_cnn_cascade** | **58.98%** | 53.22% | 100.0% | `63,572` | **0.2649** | 10,922 B | 26.81 KB | 0.03934 | 11,133.2 | 52,489.7 | EE=24.6% |
| `M08` | **M08_hybrid_dtw_lda** | **49.59%** | 45.92% | 100.0% | `9,108` | **0.0379** | 27,000 B | 22.51 KB | 0.00564 | 65,336.6 | 325,336.7 | Top-M DP=5 |
| `M09` | **M09_hybrid_dtw_cnn** | **59.73%** | 52.92% | 100.0% | `90,857` | **0.3786** | 31,922 B | 27.12 KB | 0.05622 | 7,889.1 | 37,065.4 | Top-M DP=5 |
| `M10` | **M10_hybrid_dtw_lda_cnn** | **49.26%** | 48.87% | 100.0% | `50,969` | **0.2124** | 87,122 B | 27.32 KB | 0.03154 | 11,597.8 | 54,368.6 | EE=42.0% |

---

## 3. Prova Empírica e Assintótica da Proposta de Mestrado (Modelo RAM e Otimizações DTW)

### 3.1. Escalonamento Assintótico de Tempo e Espaço vs. Limite Físico de 512 KB SRAM

| Comprimento ($N$) | Banda $w$ ($10\%N$) | DTW Clássico $\mathcal{O}(N^2)$ Células | SRAM Clássico (Int32/F32) | Cabe em 512 KB? | Sakoe-Chiba $\mathcal{O}(w\cdot N)$ Células | SRAM 2 Linhas ($\mathcal{O}(N)$) | Redução de Células | `LB_Keogh` $\mathcal{O}(N)$ Ops |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `20` | `2` | 400 | 1,600 B | Sim | 94 | 160 B | **4.26×** | 20 |
| `40` | `4` | 1,600 | 6,400 B | Sim | 340 | 320 B | **4.71×** | 40 |
| `100` | `10` | 10,000 | 40,000 B | Sim | 1,990 | 800 B | **5.03×** | 100 |
| `200` | `20` | 40,000 | 160,000 B | Sim | 7,780 | 1,600 B | **5.14×** | 200 |
| `400` | `40` | 160,000 | 640,000 B | **NÃO (ESTOURADO)** | 30,760 | 3,200 B | **5.20×** | 400 |

### 3.2. Speedup Medido em Silício Emulado (`ESP32-S3` QEMU `CCOUNT`) — Progressão DTW

- **Ozdemir 4CH (10 Classes):** Clássico $\mathcal{O}(N^2)$ = `0.163 ms` $\rightarrow$ Sakoe-Chiba $\mathcal{O}(w\cdot N)$ = `0.045 ms` (**3.60×** mais rápido) $\rightarrow$ `LB_Keogh` $\mathcal{O}(N)$ (**poda de 84.7% dos templates**) = **`0.011 ms`** (**15.28× speedup total vs. Clássico**, com 0,00% perda de acurácia frente ao Sakoe-Chiba).
- **NinaPro 12CH (50 Classes):** Clássico $\mathcal{O}(N^2)$ = `1.250 ms` $\rightarrow$ Sakoe-Chiba $\mathcal{O}(w\cdot N)$ = `0.316 ms` (**3.95×** mais rápido) $\rightarrow$ `LB_Keogh` $\mathcal{O}(N)$ (**poda de 95.0% dos templates**) = **`0.063 ms`** (**19.96× speedup total vs. Clássico**, com 0,00% perda de acurácia frente ao Sakoe-Chiba).

---

## 4. Testes de Robustez Fisiológica (Seção 3.3 da Proposta de Mestrado)

### 4.1. Variação de Velocidade do Gesto (*Time-Warping* até 200% — Subconjunto de 1.500 Janelas)

| Modelo | Ozdemir 100% | Ozdemir 125% | Ozdemir 150% | Ozdemir 200% | NinaPro 100% | NinaPro 125% | NinaPro 150% | NinaPro 200% |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **M01_micro_lda_q7** | 81.3% | 68.6% | 57.3% | 45.3% | 47.3% | 22.3% | 9.4% | 4.4% |
| **M02_cnn1d_int8** | 80.6% | 64.7% | 52.7% | 39.4% | 59.3% | 28.5% | 8.6% | 4.0% |
| **M03_dtw_classic_on2** | 68.2% | 66.4% | 65.8% | 68.5% | 42.9% | 43.3% | 43.5% | 42.9% |
| **M04_dtw_sakoe_chiba** | 68.2% | 66.4% | 65.8% | 68.5% | 42.9% | 43.3% | 43.5% | 42.9% |
| **M05_dtw_lb_keogh** | 68.2% | 66.4% | 65.8% | 68.5% | 42.9% | 43.3% | 43.5% | 42.9% |
| **M06_hybrid_lda_cnn_head** | 81.2% | 68.2% | 58.3% | 45.2% | 48.7% | 25.4% | 9.9% | 5.8% |
| **M07_hybrid_lda_cnn_cascade** | 81.2% | 68.2% | 58.3% | 46.2% | 58.6% | 28.7% | 9.2% | 4.2% |
| **M08_hybrid_dtw_lda** | 81.4% | 68.8% | 57.4% | 45.8% | 50.1% | 27.5% | 11.6% | 5.6% |
| **M09_hybrid_dtw_cnn** | 81.6% | 66.4% | 55.5% | 44.0% | 60.2% | 33.6% | 9.6% | 4.6% |
| **M10_hybrid_dtw_lda_cnn** | 82.5% | 71.1% | 61.5% | 48.9% | 50.3% | 24.9% | 9.9% | 4.7% |

### 4.2. Simulação de *Electrode Shift* (20% Acoplamento Cruzado + 15% Atenuação de Ganho)

| Modelo | Ozdemir Nominal | Ozdemir *Shift* ($\Delta$) | NinaPro Nominal | NinaPro *Shift* ($\Delta$) |
| :--- | :-: | :-: | :-: | :-: |
| **M01_micro_lda_q7** | 81.27% | 57.07% (-24.20 pp) | 47.27% | 41.07% (-6.20 pp) |
| **M02_cnn1d_int8** | 80.60% | 61.27% (-19.33 pp) | 59.33% | 43.60% (-15.73 pp) |
| **M03_dtw_classic_on2** | 68.20% | 36.00% (-32.20 pp) | 42.87% | 43.87% (+1.00 pp) |
| **M04_dtw_sakoe_chiba** | 68.20% | 36.00% (-32.20 pp) | 42.87% | 43.87% (+1.00 pp) |
| **M05_dtw_lb_keogh** | 68.20% | 36.00% (-32.20 pp) | 42.87% | 43.87% (+1.00 pp) |
| **M06_hybrid_lda_cnn_head** | 81.20% | 58.87% (-22.33 pp) | 48.73% | 40.47% (-8.27 pp) |
| **M07_hybrid_lda_cnn_cascade** | 81.20% | 59.13% (-22.07 pp) | 58.60% | 44.73% (-13.87 pp) |
| **M08_hybrid_dtw_lda** | 81.40% | 57.00% (-24.40 pp) | 50.07% | 47.60% (-2.47 pp) |
| **M09_hybrid_dtw_cnn** | 81.60% | 58.40% (-23.20 pp) | 60.20% | 45.80% (-14.40 pp) |
| **M10_hybrid_dtw_lda_cnn** | 82.47% | 57.80% (-24.67 pp) | 50.27% | 42.07% (-8.20 pp) |

---

## 5. Comparação Multi-Arquitetura ESP32 vs. ESP32-S3 & Build ESP-IDF v5.3.2

- **ELF Bare-Metal QEMU (`esp32s3`):** `.text=169,691 B`, `.data=288 B`, `.bss=90,360 B` (Total DRAM = `260,339 B`).
- **ELF Bare-Metal QEMU (`esp32` LX6):** `.text=169,747 B`, `.bss=90,360 B`.
- **Binário Nativo ESP-IDF v5.3.2 (`semg_esp32s3.bin`):** `240,512` bytes compilado com zero warnings.
- **Hardware Físico (`/dev/ttyACM0`):** `PHYSICAL_ESP32S3_HIL`.
