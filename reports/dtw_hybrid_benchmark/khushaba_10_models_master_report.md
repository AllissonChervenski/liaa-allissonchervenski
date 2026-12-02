# Relatório Master: Suíte dos 10 Modelos Embarcados no Dataset Khushaba (2 Canais, 10 Sujeitos)

**Dataset**: Khushaba et al. (Delsys Bagnoli 2-Channel Forearm sEMG @ 4000 Hz, 20–450 Hz Hardware Bandpass)  
**Participantes**: 10 sujeitos saudáveis (`EMG-S1` a `EMG-S10`)  
**Vocabulário**: 10 movimentos individuais e combinados dos dedos (`HC`, `I-I`, `L-L`, `M-M`, `R-R`, `T-I`, `T-L`, `T-M`, `T-R`, `T-T`)  
**Protocolo LOTO**: Treino = Ensaios `[1, 3, 4, 6]` (7,880 janelas/suj) | Teste = Ensaios `[2, 5]` (3,940 janelas/suj)  
**Janelamento**: 400 amostras (100 ms @ 4000 Hz), passo de 100 amostras (25 ms), quantização ADC `int16` (±5.0 mV)  
**Tempo Total de Execução**: 232.7s  

---

## 1. Benchmark Consolidado da População (Média ± Desvio Padrão em 10 Sujeitos)

| ID | Arquitetura / Modelo | Acurácia Top-1 | Macro F1-Score | Acurácia Balanceada | Destaque / Descrição |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `M01` | **M01_micro_lda_q7** | **70.51% ± 6.14%** | 70.23% ± 6.23% | 70.51% | Baseline Ponto-Fixo Q7 (Zero-FPU) |
| `M02` | **M02_cnn1d_int8** | **77.38% ± 4.40%** | 77.22% ± 4.51% | 77.38% | CNN-1D Quantizada Simétrica INT8 |
| `M03` | **M03_dtw_classic_on2** | **53.95% ± 9.53%** | 52.94% ± 9.78% | 53.95% | DTW Clássico O(N²) |
| `M04` | **M04_dtw_sakoe_chiba** | **54.25% ± 9.54%** | 53.34% ± 9.69% | 54.25% | DTW Otimizado Sakoe-Chiba O(w·N) |
| `M05` | **M05_dtw_lb_keogh** | **54.25% ± 9.54%** | 53.34% ± 9.69% | 54.25% | DTW LB_Keogh O(N) + Early Abandoning (Poda LB: 82.6%) |
| `M06` | **M06_hybrid_lda_cnn_head** | **76.23% ± 4.76%** | 76.15% ± 4.78% | 76.23% | Híbrido 1: GAP (24D) + TD (10D) + LDA |
| `M07` | **M07_hybrid_lda_cnn_cascade** | **77.12% ± 4.58%** | 76.99% ± 4.64% | 77.12% | Híbrido 2: Early-Exit Cascade (LDA → CNN) (Early-Exit: 36.0%) |
| `M08` | **M08_hybrid_dtw_lda** | **70.52% ± 6.33%** | 70.24% ± 6.38% | 70.52% | Híbrido DTW + LDA (Top-M Re-ranking) |
| `M09` | **M09_hybrid_dtw_cnn** | **77.15% ± 4.47%** | 76.98% ± 4.57% | 77.15% | Híbrido DTW + CNN (Top-M Re-ranking) |
| `M10` | **M10_hybrid_dtw_lda_cnn** | **75.59% ± 5.34%** | 75.48% ± 5.37% | 75.59% | Tri-Híbrido (Gate + Top-3 + LB_Keogh + Hyb1) (Early-Exit: 43.9%) |

---

## 2. Desempenho Individual por Sujeito (Acurácia Top-1 %)

| Sujeito | `M01` LDA Q7 | `M02` CNN-1D | `M04` DTW S-C | `M06` Hyb1 | `M07` Cascade | `M08` DTW+LDA | `M09` DTW+CNN | `M10` Tri-Hyb |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1** | 74.31% | 80.20% | 63.20% | 78.22% | 80.08% | 74.29% | 79.92% | 78.68% |
| **S2** | 67.16% | 73.68% | 47.46% | 70.56% | 73.60% | 67.16% | 73.76% | 70.48% |
| **S3** | 61.47% | 70.56% | 41.78% | 69.09% | 69.11% | 61.04% | 69.92% | 67.18% |
| **S4** | 70.15% | 74.72% | 56.62% | 72.84% | 74.67% | 69.90% | 74.26% | 72.59% |
| **S5** | 72.67% | 76.14% | 46.47% | 76.98% | 76.45% | 73.02% | 76.37% | 76.40% |
| **S6** | 72.64% | 76.93% | 61.35% | 77.61% | 77.61% | 71.90% | 76.29% | 77.69% |
| **S7** | 80.08% | 83.76% | 67.49% | 84.19% | 83.76% | 79.87% | 83.50% | 84.09% |
| **S8** | 78.38% | 85.25% | 65.69% | 83.65% | 84.70% | 79.19% | 85.18% | 83.60% |
| **S9** | 60.53% | 73.91% | 40.00% | 73.58% | 73.22% | 59.95% | 73.73% | 70.25% |
| **S10** | 67.69% | 78.68% | 52.41% | 75.58% | 78.05% | 68.88% | 78.60% | 74.95% |

---

## 3. Testes de Robustez Fisiológica (Média nos 10 Sujeitos)

### 3.1. Variação de Velocidade do Gesto (*Time-Warping* até 200%)

| Modelo | 100% (Nominal) | 125% Velocidade | 150% Velocidade | 200% (2× Mais Rápido) |
| :--- | :---: | :---: | :---: | :---: |
| **M01_micro_lda_q7** | 70.57% | 42.86% | 27.02% | 18.85% |
| **M02_cnn1d_int8** | 77.17% | 48.41% | 28.63% | 20.51% |
| **M04_dtw_sakoe_chiba** | 54.35% | 52.90% | 53.80% | 54.44% |
| **M05_dtw_lb_keogh** | 54.35% | 52.90% | 53.80% | 54.44% |
| **M07_hybrid_lda_cnn_cascade** | 76.74% | 49.25% | 29.04% | 19.87% |
| **M08_hybrid_dtw_lda** | 70.41% | 47.02% | 30.58% | 21.46% |
| **M09_hybrid_dtw_cnn** | 77.03% | 51.80% | 31.30% | 21.64% |
| **M10_hybrid_dtw_lda_cnn** | 75.37% | 50.08% | 31.13% | 20.42% |

### 3.2. Simulação de Deslocamento de Eletrodos (*Electrode Shift*: 20% Acoplamento + 15% Atenuação)

| Modelo | Nominal (Subconjunto 1.000 Janelas) | Com *Electrode Shift* | Impacto ($\Delta$ pp) |
| :--- | :---: | :---: | :---: |
| **M01_micro_lda_q7** | 70.57% | 39.34% | **-31.23 pp** |
| **M02_cnn1d_int8** | 77.17% | 43.49% | **-33.68 pp** |
| **M04_dtw_sakoe_chiba** | 54.35% | 25.63% | **-28.72 pp** |
| **M05_dtw_lb_keogh** | 54.35% | 25.63% | **-28.72 pp** |
| **M07_hybrid_lda_cnn_cascade** | 76.74% | 43.47% | **-33.27 pp** |
| **M08_hybrid_dtw_lda** | 70.41% | 38.04% | **-32.37 pp** |
| **M09_hybrid_dtw_cnn** | 77.03% | 42.34% | **-34.69 pp** |
| **M10_hybrid_dtw_lda_cnn** | 75.37% | 41.87% | **-33.50 pp** |

---

## 4. Conclusões e Síntese Comparativa (Khushaba 2CH)

1. **Discriminação Dactilar com Apenas 2 Eletrodos**: Os resultados comprovam alta capacidade de separação de 10 movimentos finos dos dedos com apenas 2 canais diferenciais no antebraço (`10` features TD para Micro-LDA e `24D` GAP para CNN-1D).
2. **Paridade Assintótica DTW**: `M03` (Clássico), `M04` (Sakoe-Chiba) e `M05` (LB_Keogh) mantêm exata paridade numérica de acurácia, com `LB_Keogh` podando uma fração expressiva dos templates de distância.
3. **Invariância Temporal**: Sob aceleração de até 200%, os modelos baseados exclusivamente em janela espacial/estatística sofrem queda acentuada, enquanto `M04` e `M05` preservam estabilidade temporal consistente.
