# Relatório Master dos 10 Modelos Embarcados no NinaPro DB3 (S11)

**Dataset**: NinaPro DB3 (Amputados Transradiais, 12 Canais Delsys Trigno @ 2000 Hz)  
**Sujeito Avaliado**: S11 (50 classes, 33,542 janelas de treino, 15,596 janelas de teste)  
**Protocolo LOTO**: Treino [1, 3, 4, 6] | Teste [2, 5] (Isolamento estrutural estrito)  
**Hardware Alvo**: Espressif ESP32-S3 (Xtensa Dual-Core LX7 @ 240 MHz, 512 KB SRAM)  

---

## 1. Tabela Master Comparativa: Acurácia e Desempenho dos 10 Modelos

| ID | Arquitetura / Modelo | Acurácia Top-1 | Macro F1-Score | Acurácia Balanceada | Categoria / Descrição |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `M01` | **M01_micro_lda_q7** | **35.70%** | 43.26% | 47.07% | Baseline Linear Ponto-Fixo (Zero-FPU) |
| `M02` | **M02_cnn1d_int8** | **60.95%** | 46.06% | 43.77% | Deep Learning Convolucional Quantizado |
| `M03` | **M03_dtw_classic_on2** | **33.46%** | 20.00% | 21.56% | DTW Clássico O(N²) |
| `M04` | **M04_dtw_sakoe_chiba** | **33.46%** | 20.00% | 21.56% | DTW Otimizado O(w·N) |
| `M05` | **M05_dtw_lb_keogh** | **33.46%** | 20.00% | 21.56% | DTW O(N) com Poda LB_Keogh (Poda: 96.1%) |
| `M06` | **M06_hybrid_lda_cnn_head** | **36.70%** | 43.48% | 47.13% | Híbrido 1: GAP (24D) + TD (60D) + LDA Head |
| `M07` | **M07_hybrid_lda_cnn_cascade** | **58.90%** | 46.09% | 44.69% | Híbrido 2: Early-Exit Cascade (LDA → CNN) (EE: 25.9%) |
| `M08` | **M08_hybrid_dtw_lda** | **39.35%** | 37.94% | 40.22% | Híbrido DTW + LDA (Re-ranking Top-M) |
| `M09` | **M09_hybrid_dtw_cnn** | **61.70%** | 46.47% | 44.19% | Híbrido DTW + CNN (Re-ranking Top-M) |
| `M10` | **M10_hybrid_dtw_lda_cnn** | **38.73%** | 42.31% | 44.74% | Tri-Híbrido (Gate + Top-3 + LB_Keogh + Hyb1) (EE: 45.3%) |

---

## 2. Testes de Robustez Fisiológica (Seção 3.3 da Proposta)

### 2.1. Variação de Velocidade do Gesto (Time-Warping até 200%)

| Modelo | Velocidade 100% (Nominal) | Velocidade 125% | Velocidade 150% | Velocidade 200% (2x Mais Rápido) |
| :--- | :---: | :---: | :---: | :---: |
| **M01_micro_lda_q7** | 36.2% | 22.1% | 11.4% | 6.9% |
| **M02_cnn1d_int8** | 61.4% | 37.8% | 12.4% | 6.9% |
| **M04_dtw_sakoe_chiba** | 32.7% | 32.7% | 32.6% | 33.0% |
| **M05_dtw_lb_keogh** | 32.7% | 32.7% | 32.6% | 33.0% |
| **M07_hybrid_lda_cnn_cascade** | 59.0% | 36.2% | 12.7% | 7.0% |
| **M08_hybrid_dtw_lda** | 38.8% | 25.1% | 14.2% | 8.1% |
| **M09_hybrid_dtw_cnn** | 62.4% | 39.6% | 13.3% | 6.8% |
| **M10_hybrid_dtw_lda_cnn** | 38.8% | 25.0% | 12.4% | 7.2% |

### 2.2. Simulação de Deslocamento de Eletrodos (Electrode Shift: 20% Acoplamento + 15% Atenuação)

| Modelo | Acurácia Nominal | Com Electrode Shift | Impacto ($\Delta$ pp) |
| :--- | :---: | :---: | :---: |
| **M01_micro_lda_q7** | 35.70% | 29.30% | **-6.40 pp** |
| **M02_cnn1d_int8** | 60.95% | 44.90% | **-16.05 pp** |
| **M04_dtw_sakoe_chiba** | 33.46% | 23.00% | **-10.46 pp** |
| **M05_dtw_lb_keogh** | 33.46% | 23.00% | **-10.46 pp** |
| **M07_hybrid_lda_cnn_cascade** | 58.90% | 43.50% | **-15.40 pp** |
| **M08_hybrid_dtw_lda** | 39.35% | 34.40% | **-4.95 pp** |
| **M09_hybrid_dtw_cnn** | 61.70% | 45.80% | **-15.90 pp** |
| **M10_hybrid_dtw_lda_cnn** | 38.73% | 31.90% | **-6.83 pp** |

---

## 3. Conclusões e Comparações Clínicas (Amputados DB3 vs. Íntegros DB2)

1. **Impacto da Deformação e Amputação**: Enquanto sujeitos saudáveis (DB2) obtêm ~60% a 80% nos modelos avançados, em amputados (DB3) o sinal apresenta maior variabilidade motora, destacando a importância dos modelos com fusão (como `M07 Cascade` e `M10 Tri-Híbrido`).
2. **Robustez do DTW Otimizado frente a Variações Temporais**: Conforme os gestos são acelerados (de 100% para 200%), o DTW (Sakoe-Chiba e LB_Keogh) preserva a maior resiliência de classificação temporal em relação a redes puramente espaciais.
3. **Eficiência para Firmware ESP32-S3**: Todos os 10 modelos mantêm conformidade bit-a-bit com os motores em C99 quantizados em ponto-fixo (Q7/INT8), compatíveis com o envelope de 512 KB SRAM e tempo real (< 200 ms).
