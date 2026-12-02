# Representação Textual Fiel dos Datasets: Posicionamento dos Eletrodos, Geometria do Membro e Gestos

Este documento fornece uma **especificação técnica e anatômica fiel** de cada um dos 4 datasets de eletromiografia de superfície (sEMG) utilizados no projeto (`Khushaba et al.`, `Ozdemir et al.`, `NinaPro DB2` e `NinaPro DB3`), estruturada para servir de referência direta para **ilustração técnica e diagramação do posicionamento dos eletrodos** e dos **gestos executados**.

> **Nota de Rigor Científico:** Todas as especificações abaixo refletem estritamente os dados, manifestos, imagens de bancada e scripts auditados do repositório. Nos casos em que um dataset não fornece coordenadas angulares exatas por canal (como no Ozdemir 4CH ou na anatomia variável dos cotos do DB3), a região anatômica é descrita explicitamente sem inventar ângulos não documentados.

---

## 0. Sistema de Coordenadas Anatômico Unificado (Para Desenho)

Para desenhar o antebraço e os sensores de forma consistente entre os 4 datasets, utilize o seguinte referencial espacial (considerando o **membro superior direito em posição anatômica/neutra**):

- **Eixo Longitudinal (`Z`, `0%` a `100%` no antebraço):**
  - `Z = 0%`: Linha da prega do cotovelo (epicôndilos umerais / articulação úmero-radial).
  - `Z = 15% a 35%`: **Terço proximal do antebraço** (região de maior massa muscular dos ventres flexores e extensores).
  - `Z = 50%`: Terço médio do antebraço.
  - `Z = 95% a 100%`: Linha estilóide do punho / carpo (região tendínea distal).
  - `Z < 0%` (acima do cotovelo): Região distal/média do braço (úmero: bíceps e tríceps braquial).
- **Eixo Azimutal / Circunferencial (`θ`, `0°` a `360°` ao redor do antebraço):**
  - `θ = 0°`: **Face Anterior / Volar** (compartimento flexor — lado da palma da mão).
  - `θ = 90°`: **Borda Lateral / Radial** (lado do polegar).
  - `θ = 180°`: **Face Posterior / Dorsal** (compartimento extensor — lado do dorso da mão).
  - `θ = 270°`: **Borda Medial / Ulnar** (lado do dedo mínimo).

---

## 1. Khushaba et al. (`2CH Fingers`)

**Fontes auditadas no repositório:** `Settings.bmp`, `Hands.bmp`, `paper.pdf` e `scripts/run_khushaba_10_models.py` em `data/raw/khushaba/Delsys_2Chans_10Classes_10Subjects_Fingers/`.

### 1.1 Cena e Condição do Membro
- **Participantes:** `10` sujeitos saudáveis (`S1` a `S10`), antebraço íntegro.
- **Postura para desenho (`Settings.bmp`):** Sujeito sentado ao lado de uma bancada, com o antebraço estendido horizontalmente sobre a mesa (ou apoiado confortavelmente em leve flexão do cotovelo), punho em posição neutra e dedos livres para flexão/extensão e pinças.
- **Hardware visível na bancada:** Amplificador **Delsys Bagnoli-8** com **2 sensores diferenciais ativos Delsys Bagnoli DE-2.1** (cápsulas retangulares pretas com abas adesivas verdes nas duas extremidades e cabo axial único) + **1 eletrodo de referência circular adesivo** branco/prateado.
- **Parâmetros do sinal:** `4.000 Hz` (`0,25 ms`/amostra), faixa ADC `±5,0 mV`, passa-faixa analógico de hardware `20–450 Hz`, `CMRR > 92 dB`.

### 1.2 Coordenadas e Narrativa de Posicionamento dos Eletrodos (`2 Canais + 1 Terra`)
1. **Eletrodo de Referência (`GND`):**
   - **Forma:** Disco circular adesivo grande (branco/prateado).
   - **Posição exata (`Hands.bmp`):** Fixado na **face anterior/volar do punho (`Z ≈ 95%–100%`, `θ ≈ 0°`)**, centralizado sobre a região distal do carpo (logo abaixo da base da palma).
2. **Canal 1 (`Ch 1` — Compartimento Flexor):**
   - **Forma:** Sensor Delsys retangular preto com abas verdes, orientado **longitudinalmente** (paralelo ao eixo do antebraço e às fibras musculares).
   - **Posição exata (`Hands.bmp`):** Fixado na **face anterior/medial do antebraço (`θ ≈ 330°–350°`)**, no **terço proximal (`Z ≈ 25%–35%` abaixo da prega do cotovelo)**, captando os feixes musculares flexores superficiais e profundos dos dedos.
3. **Canal 2 (`Ch 2` — Compartimento Extensor):**
   - **Forma:** Sensor Delsys retangular preto com abas verdes, orientado **longitudinalmente**.
   - **Posição exata (`Hands.bmp`):** Fixado na **face posterior/dorsal do antebraço (`θ ≈ 170°–190°`)**, no **terço proximal (`Z ≈ 25%–35%` abaixo do cotovelo)**, sobre os extensores dos dedos.

### 1.3 Representação Fiel dos 10 Gestos (`6` repetições × `5 s` por classe)
- **`0` (`HC-` — Hand Close):** Fechamento completo da mão; todos os cinco dedos flexionados simultaneamente em direção à palma.
- **`1` (`I-I` — Index):** Movimento isolado de flexão/extensão do **dedo indicador**, com os demais dedos relaxados/estendidos.
- **`2` (`L-L` — Little):** Movimento isolado do **dedo mínimo**, com os demais em repouso.
- **`3` (`M-M` — Middle):** Movimento isolado do **dedo médio**, com os demais em repouso.
- **`4` (`R-R` — Ring):** Movimento isolado do **dedo anelar**, com os demais em repouso.
- **`5` (`T-I` — Thumb-Index):** Pinça fina (oposição) entre a polpa do **polegar** e a do **indicador**.
- **`6` (`T-L` — Thumb-Little):** Pinça fina (oposição) entre a polpa do **polegar** e a do **mínimo**.
- **`7` (`T-M` — Thumb-Middle):** Pinça fina (oposição) entre a polpa do **polegar** e a do **médio**.
- **`8` (`T-R` — Thumb-Ring):** Pinça fina (oposição) entre a polpa do **polegar** e a do **anelar**.
- **`9` (`T-T` — Thumb):** Movimento isolado do **polegar** (flexão/oposição sem contato de pinça com os demais dedos).

---

## 2. Ozdemir et al. (`4CH Forearm` e subconjunto `2CH`)

**Fontes auditadas no repositório:** `data/manifests/ozdemir/intake_report.md`, `data/raw/ozdemir/EMG_gesture_segmentation.m`, `procedure.pptx` e arquivos `.mat` em `data/raw/ozdemir/sEMG-dataset/`.

### 2.1 Cena e Condição do Membro
- **Participantes:** `40` sujeitos saudáveis (`S1` a `S40`), idade entre `20` e `25` anos, sem histórico de distúrbios neuromusculares ou marca-passo.
- **Condição de extração:** Contrações isométricas controladas em bancada, guiadas por apresentação cronometrada em tela (`procedure.pptx`, `116` slides).
- **Hardware e sinal:** Sistema sEMG bipolar/diferencial de **4 canais** (`EMG_CH1` a `EMG_CH4`), amostragem a `2.000 Hz` (`0,5 ms`/amostra), faixa ADC `±10,0 mV` (`640 s` = `1.280.000` amostras por sujeito). Versão filtrada da base possui passa-faixa `20–450 Hz` + Notch `50 Hz`.

### 2.2 Coordenadas e Narrativa de Posicionamento dos Eletrodos (`4 Canais` / `2 Canais`)
- **Configuração `4CH`:** Um antebraço saudável e íntegro instrumentado com **4 canais bipolares/diferenciais** distribuídos no **terço proximal-médio do antebraço (`Z ≈ 20%–40%`)** sobre os principais compartimentos musculares:
  - **Quadrante Anterior/Volar (`θ ≈ 0°`) e Anterior-Ulnar (`θ ≈ 315°`):** Eletrodos posicionados sobre os **músculos flexores do punho e dos dedos** (*Flexor Carpi Radialis*, *Flexor Carpi Ulnaris* e *Flexor Digitorum*).
  - **Quadrante Posterior/Dorsal (`θ ≈ 180°`) e Posterior-Radial (`θ ≈ 135°`):** Eletrodos posicionados sobre os **músculos extensores do punho e dos dedos** (*Extensor Carpi Radialis*, *Extensor Carpi Ulnaris* e *Extensor Digitorum*).
  - *(Observação técnica: os metadados `.mat` nomeiam os canais genericamente como `EMG_Filtred_CH1..CH4`, sem especificar em graus exatos qual índice numérico corresponde a cada quadrante específico; para o desenho, represente 4 pares bipolares distribuídos circunferencialmente nos quadrantes flexor/extensor do terço proximal-médio do antebraço).*
- **Configuração `2CH` (estudo populacional M14 em `S1–S40`):** Redução para `2` canais ativos (`Ch 1` e `Ch 2`), cobrindo o par antagônico básico (grupo flexor vs. grupo extensor).

### 2.3 Representação Fiel dos 10 Gestos (`5` ciclos de `104 s` + `30 s` descanso; `6 s` ativo + `4 s` repouso)
- **`0` (`X` — `REST`):** Mão e punho em relaxamento muscular neutro absoluto, apoiados sem tensão.
- **`1` (`E` — `EXTENSION`):** Extensão dorsal do punho (dorso da mão inclinado para cima/trás).
- **`2` (`F` — `FLEXION`):** Flexão palmar do punho (palma da mão dobrada para baixo/frente).
- **`3` (`U` — `ULNAR DEVIATION`):** Desvio ulnar do punho (inclinação lateral da mão na direção do dedo mínimo).
- **`4` (`R` — `RADIAL DEVIATION`):** Desvio radial do punho (inclinação lateral da mão na direção do polegar).
- **`5` (`G` — `GRIP`):** Preensão palmar completa (fechamento firme de todos os dedos em punho).
- **`6` (`B` — `ABDUCTION`):** Abdução completa dos dedos (mão aberta com afastamento radial máximo entre todos os dedos).
- **`7` (`D` — `ADDUCTION`):** Adução dos dedos (mão estendida com todos os dedos unidos/encostados lateralmente).
- **`8` (`S` — `SUPINATION`):** Supinação do antebraço (rotação axial levando a palma da mão para cima).
- **`9` (`P` — `PRONATION`):** Pronação do antebraço (rotação axial levando a palma da mão para baixo).

---

## 3. NinaPro DB2 (`12CH Padrão-Ouro 50 Classes`)

**Fontes auditadas no repositório:** `docs/reports/relatorio_dataset_implementado_e_futuro.md`, `data/manifests/ninapro_db2/intake_report.md` e `src/models/hierarchical_taxonomy.py`.

### 3.1 Cena e Condição do Membro
- **Participantes:** `40` sujeitos saudáveis (`S1` a `S40`: `28` homens, `12` mulheres; `34` destros, `6` canhotos; idades de `24` a `44` anos).
- **Hardware e instrumentação simultânea:** **12 eletrodos ativos sem fio Delsys Trigno Wireless** (`2.000 Hz`, `±5,0 mV`, com acelerômetros triaxiais integrados), sincronizados com **luva cinemática CyberGlove** (`22` sensores sobre a mão em `E1` e `E2`), **inclinômetro bi-axial** (`2` eixos) e **célula de carga** (`6` canais em `E3` para medição de força).

### 3.2 Coordenadas Exatas e Narrativa de Posicionamento dos Eletrodos (`12 Canais`)
Um braço e antebraço saudáveis instrumentados com `12` sensores retangulares sem fio Delsys Trigno em **3 zonas anatômicas distintas**:

1. **Zona 1 — Anel Circunferencial Proximal (`Ch 1` a `Ch 8`, `8` eletrodos):**
   - **Altura longitudinal:** **Terço proximal do antebraço (`Z ≈ 20%–25%` abaixo da prega do cotovelo / junção rádio-umeral)**.
   - **Distribuição azimutal:** `8` eletrodos dispostos em **anel fechado equidistante a cada `45°`** ao redor de toda a circunferência do antebraço (`θ = 0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°`), com o eixo maior de cada sensor paralelo ao eixo longitudinal do antebraço.
2. **Zona 2 — Pontos Motores Específicos do Antebraço (`Ch 9` e `Ch 10`, `2` eletrodos):**
   - **`Ch 9`:** Posicionado sobre o ventre muscular do **Flexor Radial do Carpo (`FCR`)** — terço proximal-médio da face anterior-radial (`Z ≈ 30%–35%`, `θ ≈ 30°–45°`).
   - **`Ch 10`:** Posicionado sobre o ventre muscular do **Extensor Radial Longo do Carpo (`ECR`)** — terço proximal-médio da face posterior-radial (`Z ≈ 30%–35%`, `θ ≈ 120°–135°`).
3. **Zona 3 — Músculos do Braço / Úmero (`Ch 11` e `Ch 12`, `2` eletrodos):**
   - **`Ch 11`:** Posicionado sobre o ponto motor do **Bíceps Braquial** — face anterior do braço (`Z < 0%`, terço médio do úmero, `θ ≈ 0°`).
   - **`Ch 12`:** Posicionado sobre o ponto motor do **Tríceps Braquial** — face posterior do braço (`Z < 0%`, terço médio do úmero, `θ ≈ 180°`).

### 3.3 Representação Fiel dos 50 Gestos (`6` repetições: `5 s` contração + `3 s` repouso)
- **Classe `0` (`REST`):** Posição neutra de repouso muscular intercalada entre cada contração.
- **Exercício 1 (`E1` — Rótulos `1` a `17`, `17` classes):** `8` movimentos isomórficos de flexão e extensão de dedos individuais + `9` posturas básicas de punho (flexão, extensão, desvios, pronação/supinação).
- **Exercício 2 (`E2` — Rótulos `18` a `40`, `23` classes):** `15` preensões funcionais de objetos do cotidiano (pinças de precisão, preensão cilíndrica, esférica, gancho, lateral) + `8` posturas/alívios funcionais dos dedos.
- **Exercício 3 (`E3` — Rótulos `41` a `49`, `9` classes):** `9` padrões dinâmicos de força e gradientes de aperto mensurados com célula de carga.

---

## 4. NinaPro DB3 (`12CH Amputados Transradiais`)

**Fontes auditadas no repositório:** `docs/metodologia.html`, `docs/reports/guia_metricas_interpretacao_e_validade.md` e `scripts/run_ninapro_db3_10_models.py`.

### 4.1 Cena e Condição do Membro
- **Participantes:** `11` sujeitos **amputados transradiais reais (`S1` a `S11`)**.
- **Condição anatômica para desenho:** Diferentemente dos 3 datasets anteriores, o desenho deve retratar um **membro residual (coto transradial abaixo do cotovelo)**, sem a porção distal do antebraço, punho e mão. Observam-se **atrofia muscular**, menor circunferência e menor área útil de fixação na pele, além de possível remodelamento/translocação cirúrgica de fibras e tendões.
- **Hardware e parâmetros:** Mesmos **12 sensores sem fio Delsys Trigno Wireless** (`2.000 Hz`, `±5,0 mV`, sinal bruto exigindo filtragem causal `Butterworth` 4ª ordem `20–450 Hz` no firmware para remover artefatos mecânicos de `< 20 Hz`).

### 4.2 Coordenadas e Narrativa de Posicionamento dos Eletrodos (`12 Canais`)
- **Posicionamento adaptado ao coto residual:** Os `12` sensores Delsys Trigno são posicionados ao redor e ao longo da musculatura remanescente do **coto transradial** (`Z` comprimido entre a prega do cotovelo e a extremidade distal do coto), buscando cobrir a maior circunferência possível dos ventres flexores/extensores remanescentes e, quando aplicável, pontos proximais de bíceps/tríceps.
- **Implicação visual para desenho:** Como o comprimento útil do coto varia entre os 11 amputados, as 12 cápsulas aparecem **mais próximas entre si** (menor espaçamento inter-eletrodos) em comparação ao antebraço íntegro do DB2, explicando fisicamente o aumento de *crosstalk* e menor relação sinal-ruído (SNR).

### 4.3 Representação Fiel dos Gestos (`6` repetições: `5 s` / `3 s`)
- **Execução motora (membro fantasma / intenção motora):** Os participantes tentam executar mental e muscularmente (com ativação isométrica do coto residual) a mesma taxonomia de `50` classes do NinaPro (`REST` + `E1` + `E2` + `E3`).
- **Vocabulário efetivo:** Dependendo da preservação muscular e do conforto do coto de cada amputado, cada sujeito completa entre **`39` e `50` classes** (média populacional de **`48,4` classes**).
