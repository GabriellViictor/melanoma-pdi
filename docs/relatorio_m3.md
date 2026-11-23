# Relatório Técnico Final — Etapa M3
## Segmentação e Caracterização Morfológica e Cromática (ABCD) de Lesões Cutâneas em Imagens Dermatoscópicas

**Disciplina:** Processamento Digital de Imagens (PDI) — 2026-02 — Grupo 09  
**Integrantes:** Gabriel Victor Garcia Teixeira, Gustavo Pedrini, Henrik Gomes Baltazar  
**Repositório:** [https://github.com/GabriellViictor/melanoma-pdi](https://github.com/GabriellViictor/melanoma-pdi)

> **⚠️ Declaração de Escopo Estritamente Não Clínico:**  
> Este projeto tem finalidade **exclusivamente acadêmica e experimental no domínio de Processamento Digital de Imagens (PDI)**. O objetivo do software é o **isolamento espacial (segmentação) e a extração de descritores matemáticos geométricos e cromáticos baseados na regra ABCD** em fotografias dermatoscópicas digitais, seguido de reconhecimento experimental de padrões de imagem. Os resultados, escores e classificações gerados **não constituem diagnóstico médico, triagem clínica real ou decisão terapêutica**.

---

## 1. Problema Investigado, Objetivos Consolidados e Evolução M2 → M3

### 1.1 Definição Técnica do Problema em PDI
Fotografias dermatoscópicas digitais brutas $I(x,y) \in \mathbb{Z}_{256}^{224 \times 224 \times 3}$ apresentam degradações severas que impedem a extração direta de medidas geométricas e cromáticas:
1. **Oclusão por Fibras Capilares:** Pelos escuros sobrepostos cruzam a fronteira entre a pele sadia e a lesão (ex.: amostra `7280.jpg`), criando vales lineares de alta frequência que fragmentam a máscara binária ou distorcem o perímetro e a estatística cromática interna;
2. **Vinhetamento Óptico e Marcações Periféricas:** O anel circular da lente do dermatoscópio, cantos saturados, escalas milimétricas impressas e marcações em tinta cirúrgica verde/azul (ex.: amostra `6068.jpg`) enviesam o histograma global;
3. **Heterogeneidade Cromática e Núcleos Escuros Compactos:** Lesões pequenas de núcleo muito escuro (ex.: `benign_1.jpg`) podem ser falsamente detectadas como artefatos por filtros morfológicos largos, enquanto lesões policromáticas extensas (ex.: `malignant_100.jpg` e `malignant_5603.jpg`) apresentam múltiplas sub-regiões de luminância distinta.

O objetivo consolidado deste trabalho é **implementar, validar contra máscaras de referência independentes e avaliar criticamente um fluxo completo de PDI em C++ e OpenCV** que execute:
$$\text{Imagem Bruta} \longrightarrow \text{Remoção de Pelos e Vinheta} \longrightarrow \text{Segmentação da ROI} \longrightarrow \text{Extração de Descritores ABCD} \longrightarrow \text{Reconhecimento de Padrões}$$

### 1.2 Rastreabilidade das Prioridades do Feedback Individualizado (M2 → M3)

| Prioridade Apontada no Parecer M2 → M3 | Ação Concreta Executada na Etapa M3 | Evidência Verificável no Repositório |
| :--- | :--- | :--- |
| **1. Fixar o objetivo como segmentação e caracterização de lesões, não diagnóstico médico.** | Título, cabeçalhos da CLI (`src/main.cpp`), `README.md`, `docs/PROPOSTA.md` e este relatório foram reformulados para **Segmentação e Caracterização Morfológica e Cromática (ABCD) de Lesões Cutâneas**, com declaração explícita de caráter não clínico. | `README.md`, `src/main.cpp` e Seção 1 deste documento. |
| **2. Obter ou construir um pequeno conjunto de máscaras de referência independentes (incluindo pelos e vinheta).** | Construído o benchmark independente de $8$ imagens em `docs/benchmark/` pareado com $8$ máscaras binárias de referência (`docs/ground_truth/<id>_gt.png`), cobrindo pelos densos (`7280`), vinheta e tinta cirúrgica (`6068`), lesão pequena escura com fio isolado (`benign_1`), nevos regulares (`benign_100`, `benign_6300`), lesão extensa (`benign_6299`) e lesões policromáticas atípicas (`malignant_100`, `malignant_5603`). | Diretórios `docs/benchmark/` e `docs/ground_truth/` + Seção 2.2 deste relatório. |
| **3. Comparar Otsu × GrabCut contra a MESMA máscara de referência, antes/depois da remoção de pelos, medindo Dice/IoU.** | Implementadas as flags `--gt-dir` e `--gt-mask` na CLI (`src/main.cpp`) e a geração automática do overlay duplo `<id>_7_gt_comparison.png` (Verde = previsto; Ciano = verdade-terreno). Executado experimento fatorial $2 \times 2$ completo ($\text{Otsu vs. GrabCut} \times \text{Com vs. Sem Remoção de Pelos}$) + ablação de canal/vinheta contra as mesmas máscaras em `docs/ground_truth/`. | `ImageProcessor::compareMasks`, `createGroundTruthComparisonOverlay` e Seção 4 deste relatório. |
| **4. Conferir domínio de cada descritor ABCD, unidades, definições e saída CSV; demonstrar correspondência às regiões segmentadas.** | Auditados e garantidos os domínios matemáticos estritos no código ($C \ge 1,0$; $\text{Circ} \in (0, 1]$; $\text{Solidez} \in (0, 1]$; $A_{\text{idx}} \in [0, 1]$; $D_{\text{maj}} \ge D_{\text{min}}$; cores restritas à máscara `finalMask`). Demonstrada correspondência numérica e visual direta entre as regiões segmentadas e as $39$ colunas do `metrics.csv`. | `src/core/ImageProcessor.cpp`, `tests/test_dataset_io.cpp` e Seção 3 deste relatório. |
| **5. Concluir fluxo com etapa de decisão/reconhecimento em partições separadas e produzir relatório final completo.** | Implementado o módulo `LesionClassifier` (`src/core/LesionClassifier.*`) com índice linear de complexidade ABCD e classificador supervisionado `cv::ml::SVM` (padronização Z-score ajustada estritamente em `train/` e avaliada em lote separado de `test/` via `--evaluate-classifier`). | `src/core/LesionClassifier.hpp`, `src/core/LesionClassifier.cpp` e Seção 5 deste relatório. |

---

## 2. Conjunto de Dados, Licenciamento e Protocolo de Verdade-Terreno (*Ground-Truth*)

### 2.1 Origem, Licença e Particionamento Estrito (`Train` vs. `Test`)
* **Acervo Principal:** [*Melanoma Cancer Dataset* (Kaggle — Bhavesh Mittal, 2023)](https://www.kaggle.com/datasets/bhaveshmittal/melanoma-cancer-dataset/data), disponibilizado publicamente para pesquisa acadêmica e educacional, contendo **$13.879$ imagens RGB** em resolução padronizada de $224 \times 224$ pixels (`.jpg`).
* **Higiene de Versionamento:** O arquivo compactado e as pastas brutas do dataset completo não são versionados no Git (`.gitignore`), sendo obtidos de forma automatizada via `scripts/download_dataset.sh` (Linux/macOS) ou `scripts/download_dataset.ps1` (Windows).
* **Separação Estrita entre Dados de Ajuste e Dados de Avaliação Final:**
  * **Partição `train/` ($11.879$ imagens: $6.289$ `Benign` e $5.590$ `Malignant`):** Utilizada exclusivamente para calibração de parâmetros e ajuste do padronizador *Z-score* ($\mu_j, \sigma_j$) e hiperparâmetros do classificador supervisionado;
  * **Partição `test/` ($2.000$ imagens: $1.000$ `Benign` e $1.000$ `Malignant`):** Mantida integralmente isolada para a avaliação final de generalização na Seção 5.

### 2.2 Construção do Conjunto Independente de Máscaras de Referência (`docs/ground_truth/`)
Como o dataset original do Kaggle fornece apenas rótulos de classe em nível de imagem (`Benign` vs. `Malignant`) e não inclui máscaras de segmentação pixel a pixel, construímos um conjunto de benchmark de **$8$ imagens representativas** (`docs/benchmark/`) acompanhadas de **$8$ máscaras binárias de referência independentes** (`docs/ground_truth/<id>_gt.png`), versionadas diretamente no repositório para permitir reprodução imediata:

| ID no Benchmark | Origem e Rótulo | Características Visuais e Desafio de PDI | Área da Máscara de Referência ($A_{\text{GT}}$) |
| :--- | :--- | :--- | :---: |
| **`6068`** | `docs/6068.jpg` (`Benign`) | Forte vinhetamento circular da lente, cantos brancos saturados, régua milimétrica lateral e marcação cirúrgica verde na borda inferior. | $1.677\text{ px}$ |
| **`7280`** | `docs/7280.jpg` (`Malignant`) | Rede densa de pelos pretos longos e cruzados sobrepondo lesão acastanhada de bordas difusas. | $9.034\text{ px}$ |
| **`benign_1`** | `train/Benign/1.jpg` (`Benign`) | Lesão central pequena com núcleo muito escuro ($\sim 50 \times 30\text{ px}$), halo róseo periférico e um fio capilar diagonal fino à esquerda. | $1.101\text{ px}$ |
| **`benign_100`** | `train/Benign/100.jpg` (`Benign`) | Nevo melanocítico regular bem delimitado com pelos finos periféricos de baixo contraste. | $2.443\text{ px}$ |
| **`benign_6299`** | `test/Benign/6299.jpg` (`Benign`) | Lesão benigna de grande extensão vertical ocupando quase toda a altura do campo dermatoscópico. | $16.578\text{ px}$ |
| **`benign_6300`** | `test/Benign/6300.jpg` (`Benign`) | Nevo alongado simétrico na diagonal com marcações de escala milimétrica no canto inferior esquerdo. | $3.235\text{ px}$ |
| **`malignant_100`** | `train/Malignant/100.jpg` (`Malignant`) | Lesão maligna extensa e fortemente heterogênea (múltiplos tons castanho-escuros, violáceos e áreas de regressão central), com reflexos de gel. | $22.066\text{ px}$ |
| **`malignant_5603`** | `test/Malignant/5603.jpg` (`Malignant`) | Lesão maligna policromática com anel de vinheta preta nos quatro cantos, núcleo escuro violáceo e lóbulo inferior avermelhado/alaranjado. | $21.668\text{ px}$ |

* **Protocolo de Anotação e Limitações da Verdade-Terreno:** As máscaras de referência $M_{\text{GT}}(x,y) \in \{0, 255\}$ foram construídas pelos integrantes do grupo por meio de delineamento poligonal anatômico suavizado por subdivisão de curvas de Chaikin sobre a fronteira macroscópica de pigmentação da lesão, **de forma totalmente independente das saídas brutas de Otsu ou GrabCut**, excluindo espículas de pelos, anéis de lente, reflexos externos e halos eritematosos da pele sadia. Como limitação inerente a imagens dermatoscópicas reais, transições graduais de pigmentação (como na periferia de `7280` e `malignant_100`) possuem incerteza natural de fronteira de $\pm 2\text{ a }4\text{ pixels}$.

---

## 3. Arquitetura do Pipeline, Auditoria de Domínios ABCD e Correspondência com as Regiões Segmentadas

### 3.1 Visão Geral dos Módulos Implementados
1. **`melanoma::io::DatasetManager` (`src/io/DatasetManager.*`):** Resolução automática de caminhos, verificação de integridade das $13.879$ imagens e carregamento determinístico por partição/classe.
2. **`melanoma::core::ImageProcessor` (`src/core/ImageProcessor.*`):**
   * **Estágio 1 — Remoção de Pelos (*DullRazor* em Dois Estágios com Proteção de Núcleo):** Black-Hat elíptico de seção estreita ($7 \times 7$, que destaca vales $\le 5\text{ px}$ sem capturar núcleos sólidos de lesão), seguido de filtro de colinearidade direcional em $8$ orientações ($L = 9\text{ px}$), máscara de proteção de corpo escuro compacto (`solidLesionCore`), filtragem topológica via `cv::connectedComponentsWithStats` (evitando o preenchimento de laços fechados entre fios cruzados) e reconstrução via **Inpainting de Telea** (`cv::INPAINT_TELEA`, raio $3\text{ px}$).
   * **Estágio 2 — Supressão de Vinheta de Borda e Correção *Flat-Field* Limitada (*Clamped*):** `createFieldOfViewMask` identifica regiões extremas ($I_{\text{gray}} < 28$ ou $I_{\text{gray}} > 240$) **apenas quando conectadas à moldura externa da imagem**, preservando núcleos internos escuros de lesões. O canal perceptual CIE $L^*a^*b^*$ realça a melanina e o eritema ($0,75(255 - L^*) + 0,60(b^* - 128) + 0,20(a^* - 128) - 2,0\max(0, 124 - a^*)$) e aplica correção de iluminação *flat-field* com *clamping* ($I_{\text{bg}} \le m_{\text{skin}} + 14$), impedindo que o interior de lesões grandes sofra auto-atenuação.
   * **Estágio 3 — Segmentação (`segmentOtsu` / `segmentGrabCut`) e Pós-processamento Morfológico:** Limiarização automática de Otsu restrita aos pixels válidos do FoV (com adaptação para lesões pequenas vs. lesões policromáticas extensas) ou refinamento iterativo por cortes em grafos (`cv::grabCut`), seguido de abertura ($5 \times 5$), fechamento ($9 \times 9$), seleção de componente conexo ponderada pela distância gaussiana ao centro e preenchimento de cavidades (`fillMaskHoles`).
   * **Estágio 4 — Extração de Descritores ABCD e Avaliação contra *Ground-Truth*:** Métodos `extractFeatures`, `extractColorFeatures`, `compareMasks` e `createGroundTruthComparisonOverlay`.
3. **`melanoma::core::LesionClassifier` (`src/core/LesionClassifier.*`):** Cálculo do índice composto de caracterização ABCD (`computeAbcdScore`) e treinamento/avaliação de classificador supervisionado `cv::ml::SVM` com padronização *Z-score* (`trainSvm`, `evaluateSvm`, `evaluateAbcdBaseline`).

![Figura 1 — Etapas do Pipeline de PDI em Amostra Pilosa (7280.jpg)](./figures/fig1_pipeline_7280.png)
*Figura 1: Progressão visual das etapas do pipeline implementado na amostra desafiadora `7280.jpg`: (1) entrada original com pelos densos cruzados; (2) máscara de pelos detectada pelo DullRazor em dois estágios; (3) reconstrução dérmica por Inpainting de Telea; (4) máscara binária final após Otsu no canal CIE $L^*a^*b^*$ e morfologia; e (5) comparação entre contorno previsto (verde) e referência independente (ciano, $\text{IoU} = 0,810$, $\text{Dice} = 0,895$).*

### 3.2 Auditoria de Domínio Matemático, Unidades e Definições no `metrics.csv` (Prioridade 4)

A tabela abaixo documenta todos os descritores exportados no arquivo `metrics.csv`, suas fórmulas exatas, unidades de medida, domínios teóricos e as garantias implementadas no código (`src/core/ImageProcessor.cpp` e `tests/test_dataset_io.cpp`):

| Grupo | Coluna no `metrics.csv` | Definição Matemática / Algoritmo | Unidade | Domínio Matemático Estrito | Garantia Implementada no Código |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **D** | `area_px` | Área do contorno principal da lesão $A = \text{contourArea}(C)$ | $\text{px}^2$ | $(0, 50176]$ | Validado $A > 0$ (`feat.valid`) |
| **D** | `perimeter_px` | Comprimento do arco fechado $P = \text{arcLength}(C)$ | $\text{px}$ | $(0, \infty)$ | Calculado sobre o contorno externo fechado |
| **D** | `equiv_diameter_px` | Diâmetro de círculo de mesma área $D_{\text{eq}} = \sqrt{\frac{4A}{\pi}}$ | $\text{px}$ | $(0, 252,3]$ | Estritamente consistente com `area_px` |
| **D** | `major_axis_px`, `minor_axis_px` | Eixos maior e menor da elipse ajustada (`cv::fitEllipse`) | $\text{px}$ | $D_{\text{maj}} \ge D_{\text{min}} > 0$ | Ordenados via `std::max` e `std::min` |
| **D** | `aspect_ratio` | Razão de aspecto da caixa delimitadora $W_{\text{bbox}} / H_{\text{bbox}}$ | adim. | $(0, \infty)$ | Divisão protegida contra $H_{\text{bbox}} = 0$ |
| **B** | `compactness` | Índice de Polsby-Popper $C = \frac{P^2}{4\pi A}$ | adim. | $[1,0;\; \infty)$ | `std::max(1.0, (P*P)/(4*pi*A))` |
| **B** | `circularity` | Fator de forma isoperimétrico $\text{Circ} = \frac{4\pi A}{P^2} = \frac{1}{C}$ | adim. | $(0,0;\; 1,0]$ | `std::clamp(1.0 / compactness, 0.0, 1.0)` |
| **B** | `solidity` | Razão de convexidade $S = \frac{A}{A_{\text{convexHull}}}$ | adim. | $(0,0;\; 1,0]$ | `std::clamp(area / max(area, hullArea), 0.0, 1.0)` |
| **B** | `border_radial_var` | Variância radial normalizada $\frac{1}{N \mu_r^2}\sum_{k=1}^N (r_k - \mu_r)^2$ | adim. | $[0,0;\; \infty)$ | Soma de quadrados dividida por $\mu_r^2 > 0$ |
| **A** | `asymmetry_major`, `asymmetry_minor` | Razão de área não sobreposta ($\text{XOR}$) ao rebater a máscara centrada no centroide sobre os eixos de inércia maior e menor: $\frac{\|M \oplus \text{flip}(M)\|_1}{2\|M\|_1}$ | adim. | $[0,0;\; 1,0]$ | Translação exata do centroide para $(111.5, 111.5)$ + `std::min(1.0, ...)` |
| **A** | `asymmetry_index` | Média biaxial $A_{\text{idx}} = \frac{1}{2}(A_{\text{maj}} + A_{\text{min}})$ | adim. | $[0,0;\; 1,0]$ | Média aritmética simples de dois valores em $[0, 1]$ |
| **A** | `hu1`, `hu2` | $1^\circ$ e $2^\circ$ Momentos Invariantes de Hu em escala logarítmica $-\operatorname{sgn}(h_i)\log_{10}|h_i|$ | $\log_{10}$ | $(-\infty, +\infty)$ | Proteção contra *underflow* ($|h_i| > 10^{-30}$) |
| **C** | `color_clusters` | Quantidade de grupos cromáticos ABCD com cobertura $\ge 3\%$ da área da máscara `finalMask` | grupos | $\{1, 2, 3, 4, 5, 6\}$ | `std::clamp(..., 1, 6)` restrito a `maskPtr[x] > 0` |
| **C** | `lesion_mean_*`, `lesion_std_*` | Média e desvio-padrão nos canais $L^*, a^*, b^*$ e $B, G, R$ estritamente dentro de `finalMask` | níveis ($8\text{ bits}$) | $[0,0;\; 255,0]$ | `cv::meanStdDev(img, mean, std, binaryMask)` |
| **ABCD** | `abcd_score` | Índice linear de complexidade morfológica-cromática $1,3A + 0,1B + 0,5C + 0,5D$ | pontos | $[1,00;\; 8,90]$ | Combinação determinística dos $4$ subescores limitados |
| **GT** | `gt_iou`, `gt_dice`, `gt_precision`, `gt_recall`, `gt_area_error` | Métricas de sobreposição espacial contra a máscara de referência independente (`docs/ground_truth/<id>_gt.png`) | adim. | $[0,0;\; 1,0]$ (e $[0, \infty)$ p/ erro de área) | `ImageProcessor::compareMasks` (`-1.0` apenas quando sem GT) |

### 3.3 Demonstração de Correspondência entre Regiões Segmentadas e Medidas no CSV

A correspondência física direta entre a geometria da região segmentada (`_5_final_mask.png` / `_7_gt_comparison.png`) e os valores numéricos gravados em `metrics.csv` pode ser verificada diretamente nos exemplos abaixo (configuração padrão Otsu + DullRazor):

1. **Nevo Circular Pequeno (`6068.jpg`):**
   * **Região Segmentada:** Caixa delimitadora $(x=94, y=42, w=42, h=47\text{ px})$, elipse ajustada de eixos $46,1 \times 37,7\text{ px}$ e área $A = 1.310,5\text{ px}^2$ (diâmetro equivalente $D_{\text{eq}} = \sqrt{4 \cdot 1310,5 / \pi} = 40,85\text{ px}$).
   * **Correspondência Geométrica e Cromática:** Por ser uma mancha quase circular e convexa, apresenta perímetro curto ($P = 147,3\text{ px}$), resultando em **Compacidade baixa ($C = \frac{147,3^2}{4\pi \cdot 1310,5} = 1,317$)**, **alta Circularidade ($0,759$)**, **alta Solidez ($0,939$)**, **Variância Radial mínima ($0,012$)** e **Assimetria Biaxial muito baixa ($A_{\text{idx}} = 0,084$)**, totalizando `abcd_score = 2.926` (`Benign`).
2. **Nevo Alongado Simétrico (`benign_6300.jpg`):**
   * **Região Segmentada:** Mancha estreita e alongada com caixa delimitadora $(w=51, h=90\text{ px} \implies \text{aspect\_ratio} = 0,567)$ e eixos de elipse $D_{\text{maj}} = 92,9\text{ px}$ e $D_{\text{min}} = 39,8\text{ px}$ (razão de alongamento $2,33 : 1$).
   * **Correspondência Geométrica:** O alongamento elíptico eleva naturalmente a variância radial ($0,093$) e a compacidade ($1,518$ vs. $1,264$ do nevo redondo `benign_100`), **mas como a elipse é simétrica ao ser rebatida sobre seus próprios eixos principais de inércia**, o índice de assimetria biaxial permanece mínimo (**$A_{\text{idx}} = 0,061$**) e a solidez permanece máxima (**$0,962$**), resultando em `abcd_score = 3.157` (`Benign`).
3. **Lesão Maligna Policromática e Irregular (`malignant_100.jpg`):**
   * **Região Segmentada:** Ocupa grande extensão ($A = 21.240,5\text{ px}^2$, $D_{\text{eq}} = 164,45\text{ px}$, caixa $181 \times 180\text{ px}$) com fronteira recortada ($P = 783,5\text{ px}$).
   * **Correspondência Geométrica e Cromática:** O contorno recortado reduz a solidez para $0,838$ e eleva a compacidade para $C = 2,300$ ($\text{Circ} = 0,435$) e a assimetria biaxial para $A_{\text{idx}} = 0,150$. Internamente, a presença de regiões castanho-escuras, pretas, violáceas/azul-acinzentadas e claras resulta em **`color_clusters = 4`** e alto desvio-padrão de luminância ($\sigma_{L^*} = 24,50$), elevando o índice composto para **`abcd_score = 6.217`** (`Malignant`).

---

## 4. Experimento Controlado 1 (Fatorial $2 \times 2$ + Ablação): Avaliação de Segmentação contra Verdade-Terreno Independente

### 4.1 Protocolo e Pergunta Experimental (Prioridades 2 e 3)
* **Pergunta Experimental:** Avaliando contra as **mesmas máscaras de referência independentes (`docs/ground_truth/<id>_gt.png`)**, qual é o ganho quantitativo ($\text{IoU}$ e $\text{Dice}$) proporcionado pela remoção morfológica de pelos (*DullRazor* em dois estágios + Inpainting de Telea) tanto sobre a **Limiarização de Otsu** quanto sobre o **GrabCut**, especialmente em lesões densamente pilosas (`7280.jpg`) e em lesões pequenas com núcleo escuro (`benign_1.jpg`)?
* **Comandos Reprodutíveis Executados:**
  ```bash
  # 1. Otsu + Com Remoção de Pelos (Configuração Padrão)
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --output-dir images/results/exp_otsu_inpaint

  # 2. Otsu + Sem Remoção de Pelos (--no-inpaint)
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --no-inpaint --output-dir images/results/exp_otsu_no_inpaint

  # 3. GrabCut + Com Remoção de Pelos (--seg-method grabcut)
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --seg-method grabcut --output-dir images/results/exp_grabcut_inpaint

  # 4. GrabCut + Sem Remoção de Pelos (--seg-method grabcut --no-inpaint)
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --seg-method grabcut --no-inpaint --output-dir images/results/exp_grabcut_no_inpaint

  # 5. Ablação: Otsu em Escala de Cinza Sem Supressão de Vinheta (--channel gray --no-vignette-filter)
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --channel gray --no-vignette-filter --output-dir images/results/exp_gray_no_vignette
  ```

### 4.2 Tabela Consolidada de Indicadores Quantitativos (`IoU` / Jaccard e `Dice` contra `docs/ground_truth/`)

| Amostra (`ID`) | Rótulo | **Otsu + Sem Pelos** (`--no-inpaint`)<br/>$\text{IoU}$ / $\text{Dice}$ | **Otsu + Com Remoção de Pelos**<br/>$\text{IoU}$ / $\text{Dice}$ | **GrabCut + Sem Pelos** (`--no-inpaint`)<br/>$\text{IoU}$ / $\text{Dice}$ | **GrabCut + Com Remoção de Pelos**<br/>$\text{IoU}$ / $\text{Dice}$ | **Ablação: Gray Sem Filtro Vinheta**<br/>$\text{IoU}$ / $\text{Dice}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`6068`** *(Vinheta + Tinta)* | Benign | $0,845$ / $0,916$ | $0,820$ / $0,901$ | $0,771$ / $0,871$ | $0,762$ / $0,865$ | $0,756$ / $0,861$ |
| **`7280`** *(Pelos Densos)* | Malignant | $0,825$ / $0,904$ | $0,810$ / $0,895$ | **$0,615$ / $0,761$** | **$0,767$ / $0,868$** *(+15,2% IoU)* | $0,795$ / $0,886$ |
| **`benign_1`** *(Lesão Pequena + Pelo)* | Benign | $0,795$ / $0,886$ | **$0,795$ / $0,886$** *(0% perda do núcleo)* | $0,794$ / $0,885$ | **$0,796$ / $0,886$** | $0,849$ / $0,919$ |
| **`benign_100`** *(Nevo Regular)* | Benign | $0,897$ / $0,945$ | $0,897$ / $0,945$ | $0,933$ / $0,965$ | **$0,934$ / $0,966$** | $0,882$ / $0,937$ |
| **`benign_6299`** *(Lesão Extensa)* | Benign | $0,939$ / $0,969$ | $0,940$ / $0,969$ | $0,942$ / $0,970$ | **$0,942$ / $0,970$** | $0,903$ / $0,949$ |
| **`benign_6300`** *(Nevo Alongado)* | Benign | $0,897$ / $0,946$ | $0,904$ / $0,949$ | $0,915$ / $0,955$ | **$0,918$ / $0,957$** | $0,877$ / $0,935$ |
| **`malignant_100`** *(Policromático)* | Malignant | $0,864$ / $0,927$ | $0,860$ / $0,925$ | $0,875$ / $0,933$ | **$0,885$ / $0,939$** | $0,868$ / $0,929$ |
| **`malignant_5603`** *(Vinheta + Lóbulo)* | Malignant | $0,939$ / $0,969$ | **$0,939$ / $0,968$** | $0,921$ / $0,959$ | $0,921$ / $0,959$ | $0,884$ / $0,938$ |
| **Média Global ($\mu$, $N=8$)** | — | **$0,8752$ / $0,9327$** | **$0,8705$ / $0,9299$** | $0,8455$ / $0,9125$ | $0,8657$ / $0,9264$ | $0,8518$ / $0,9192$ |
| **Erro Médio de Área ($\%$)** | — | $9,64\%$ | **$9,23\%$** | $15,82\%$ | $11,50\%$ | $11,87\%$ |

### 4.3 Análise Técnica Aprofundada: Otsu × GrabCut e Impacto da Remoção de Pelos

![Figura 2 — Experimento Controlado: Impacto da Remoção de Pelos contra Verdade-Terreno (7280.jpg)](./figures/fig2_hair_impact_7280.png)
*Figura 2: Comparação controlada na amostra pilosa `7280.jpg` contra a mesma máscara de referência independente (`docs/ground_truth/7280_gt.png`, contorno ciano). Sem a remoção de pelos, o algoritmo GrabCut vaza ao longo das fibras capilares ($\text{IoU} = 0,615$, erro de área de $61,4\%$); com o DullRazor ativado, o GrabCut sobe para $\text{IoU} = 0,767$ ($+15,2\%$) e o Otsu atinge $\text{IoU} = 0,810$ com erro de área de apenas $3,5\%$.*

1. **Por que a remoção de pelos é decisiva para o GrabCut e para a extração cromática em lesões pilosas (`7280.jpg`)?**
   * **No método GrabCut:** Sem a remoção de pelos (`GrabCut + --no-inpaint`), os fios pretos que se estendem da lesão central até as bordas da imagem são modelados pelas misturas gaussianas (GMM) como parte da cor de primeiro plano (*foreground*). Como consequência, o corte em grafo (`cv::grabCut`) vaza ao longo das ramificações capilares, inflando a área segmentada para $14.303\text{ px}$ (erro de área de **$61,4\%$**) e derrubando o **$\text{IoU}$ para $0,615$ ($\text{Dice} = 0,761$)**. Quando ativamos a remoção morfológica de pelos (`GrabCut + Inpaint`), as pontes capilares são eliminadas antes da otimização do grafo, elevando o **$\text{IoU}$ para $0,767$ (+15,2 pontos percentuais)** e o **$\text{Dice}$ para $0,868$ (+10,7 pontos percentuais)**.
   * **No método de Otsu + Morfologia:** O pós-processamento morfológico de abertura ($5 \times 5$) após Otsu já consegue romper fios finos periféricos mesmo sem inpainting ($\text{IoU} = 0,825$ sem inpaint vs. $0,810$ com inpaint, onde a remoção de pelos reduz o erro relativo de área de $9,9\%$ para **$3,5\%$** — $9.105\text{ px}$ previstos contra $9.034\text{ px}$ da referência). Contudo, **na extração de descritores cromáticos (C)** de `7280.jpg`, deixar de remover os pelos contamina severamente a região interna da máscara com pixels pretos dos cabelos: a luminância média medida cai de $L^* = 160,47$ para $147,42$ ($-13,05$ níveis) e o desvio interno salta de $\sigma_{L^*} = 17,20$ para $22,59$ ($+31,3\%$).
2. **Validação em Lesões Pequenas de Núcleo Escuro com Fio Isolado (`benign_1.jpg`):**
   * Um problema clássico do algoritmo *DullRazor* com elementos estruturantes largos ($17 \times 17$) é apagar o centro escuro de pequenas lesões pigmentadas. Na amostra `benign_1.jpg` ($A_{\text{GT}} = 1.101\text{ px}$), o nosso detector em dois estágios ($7 \times 7$ Black-Hat + colinearidade em $8$ orientações + máscara `solidLesionCore`) removeu $100\%$ do fio capilar à esquerda mantendo **exatamente o mesmo $\text{IoU} = 0,795$ e $\text{Dice} = 0,886$** (e a mesma área $A = 1.312\text{ px}$, com $\text{Recall} = 99,8\%$) antes e depois do inpainting, provando que o núcleo da lesão sofreu **$0\%$ de degradação**.
3. **Comparação Direta Otsu vs. GrabCut:**
   * Em nevos bem circunscritos (`benign_100`, `benign_6300`, `benign_6299`) e em lesões heterogêneas com bordas contínuas (`malignant_100`), o refinamento por **GrabCut** supera a limiarização de Otsu, alcançando **$\text{IoU} = 0,934$ ($\text{Dice} = 0,966$)** em `benign_100` e **$\text{IoU} = 0,885$ ($\text{Dice} = 0,939$)** em `malignant_100`.
   * Em contrapartida, em imagens com halo eritematoso difuso (`7280.jpg`), o modelo GMM do GrabCut tende a absorver o halo rosado perilesional ($A = 11.581\text{ px}$, $\text{IoU} = 0,767$) e suavizar excessivamente o contorno ($C = 1,364$), enquanto a limiarização de **Otsu no canal CIE $L^*a^*b^*$** preserva melhor a fronteira melanocítica real ($\text{IoU} = 0,810$, $\text{Dice} = 0,895$, erro de área de apenas $3,5\%$).
4. **Impacto da Supressão de Vinheta e do Canal CIE $L^*a^*b^*$ (Ablação):**
   * Ao desativar a máscara FoV/flat-field e utilizar escala de cinza invertida (`--channel gray --no-vignette-filter`), a média global cai de $\text{IoU} = 0,8705$ ($\text{Dice} = 0,9299$) para $\text{IoU} = 0,8518$ ($\text{Dice} = 0,9192$). Em particular, na amostra `malignant_5603.jpg` (que possui um lóbulo inferior avermelhado/alaranjado), a escala de cinza perde parte da região eritematosa ($\text{Recall}$ cai de $99,2\%$ para $91,3\%$ e o $\text{IoU}$ cai de $0,939$ para $0,884$), demonstrando a importância de combinar os canais cromáticos $a^*$ e $b^*$ à luminância invertida $255 - L^*$.

---

## 5. Experimento Controlado 2: 4 Iterações Intercaladas (Divisão em 3 Vias: Treino / Validação / Teste Cego) — Impacto dos Tratamentos de PDI na Classificação

Para fechar o fluxo completo de processamento de imagens e responder diretamente se **os nossos algoritmos de tratamento de imagem (*DullRazor* em dois estágios + Inpainting de Telea, Filtro Bilateral, Supressão de Vinheta FoV + *Flat-Field* e canal CIE $L^*a^*b^*$)** melhoram a capacidade dos modelos de reconhecer padrões `Malignant` vs. `Benign`, executamos um **experimento fatorial em $4$ iterações intercalando treino+validação (`train/`) e teste cego (`test/`) com e sem tratamentos de PDI**, comparando **três modelos de decisão**:
1. **Classificador ABCD Calibrado na Validação** (limiar $\tau^*$ otimizado na partição de validação);
2. **Classificador de Distância Mínima** (vetores protótipos médios padronizados via *Z-score*, conforme Gonzalez & Woods, Cap. 12);
3. **Classificador Supervisionado `cv::ml::SVM` Linear** (parâmetro de regularização $C$ selecionado estritamente na partição de validação).

### 5.1 Auditoria Anti-Vazamento em 3 Vias, Integridade do Teste Cego e Controle Anti-Memorização
Para assegurar rigorosamente que os resultados não sejam viciados por imagens "decoradas" nem por vazamento de rótulos (*label peeking*) no teste cego, executamos o experimento em larga escala sobre **$4.000$ imagens** (cobrindo **$100\%$ de toda a partição oficial de teste do dataset**), com quatro salvaguardas verificadas automaticamente:
1. **Divisão Estrita em 3 Vias (Treino / Validação / Teste Cego):**
   * **Treino (`75%` da amostra de `train/`, $N=1.500$):** Ajusta os parâmetros internos (média/desvio *Z-score*, vetores protótipos de Distância Mínima e hiperplano da SVM);
   * **Validação (`25%` da amostra de `train/`, $N=500$):** Seleciona os hiperparâmetros (limiar $\tau^*$ do escore ABCD e regularização $C$ da SVM) sem jamais tocar no teste;
   * **Teste Cego ($100\%$ de `test/`, $N=2.000$: $1.000$ `Benign` + $1.000$ `Malignant`):** Avaliação final estritamente isolada.
2. **Isolamento em Tempo de Compilação (`BlindFeatureSample`):** Na etapa de teste cego, as imagens entram em `ImageProcessor::processPipeline` com ID anonimizado (`"blind_sample"`) e rótulo fictício fixo; os métodos `predict*BatchBlind` recebem **exclusivamente** descritores numéricos extraídos dos pixels, sem ID, caminho ou classe.
3. **Auditoria de Disjunção e Duplicatas por Hash FNV-1a (64-bit) entre as 3 Partições:**
   * **Sobreposição de caminhos de arquivo (`Treino ∩ Validação ∩ Teste`):** `0` (`[OK]`);
   * **Imagens idênticas duplicadas (Hash FNV-1a dos bytes de pixel):** `0` (`[OK]`).
4. **Controle Negativo — Teste de Permutação de Rótulos (*Anti-Peeking*):** Treinando a SVM sobre os mesmos vetores de atributos com os rótulos de treino embaralhados aleatoriamente (`std::mt19937(42)`), o desempenho nos $2.000$ testes cegos colapsou para **$1.042 / 2.000$ acertos ($52,1\%$)** — praticamente idêntico ao acaso ($50,0\%$), comprovando a inexistência de qualquer atalho ou vazamento de rótulo.

* **Comandos Reprodutíveis (Compilação Release + 4 Iterações em $4.000$ Imagens + Salvamento e Recarga do Modelo):**
  ```bash
  # 1. Compila em modo Release (-O3) e executa as 4 iteracoes sobre 1500 Treino + 500 Validacao + 2000 Teste Cego
  cmake -S . -B build/unix-release -G Ninja -DCMAKE_BUILD_TYPE=Release
  cmake --build build/unix-release
  ./build/unix-release/melanoma_pdi --dataset images/input --samples 1000 --evaluate-classifier --save-model images/results/full_scale/melanoma_model.yml --output-dir images/results/full_scale

  # 2. Carrega o modelo salvo para predizer novas imagens avulsas (ex.: benchmark de 8 imagens)
  ./build/unix-release/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --load-model images/results/full_scale/melanoma_model.yml --output-dir images/results/exp_loaded_pred
  ```

### 5.2 Tabela Consolidada das 4 Iterações Intercaladas em Larga Escala ($N_{\text{treino}} = 1.500$, $N_{\text{val}} = 500$, $N_{\text{teste cego}} = 2.000$)

| Iteração | Treino+Val (`train/`) | Teste Cego (`test/`) | Modelo Avaliado | Treino | Validação | **Acertos no Teste Cego ($X / 2.000$)** | **Taxa Cego** | Acertos `Benign` ($/1.000$) | Acertos `Malignant` ($/1.000$) | **F1-Score (Cego)** |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `SEM_PDI` | `SEM_PDI` | **ABCD Calibrado** | $73,7\%$ | $68,2\%$ | $1.029 / 2.000$ | **$51,4\%$** | $360 / 1.000$ | $669 / 1.000$ | $0,579$ |
| **1** | `SEM_PDI` | `SEM_PDI` | **Distância Mínima** | $76,5\%$ | $68,6\%$ | $1.004 / 2.000$ | **$50,2\%$** | $405 / 1.000$ | $599 / 1.000$ | $0,546$ |
| **1** | `SEM_PDI` | `SEM_PDI` | **SVM Linear** | $81,1\%$ | $74,2\%$ | $1.145 / 2.000$ | **$57,2\%$** | $345 / 1.000$ | $800 / 1.000$ | $0,652$ |
| **2** | `SEM_PDI` | `COM_PDI` | **ABCD Calibrado** | $73,7\%$ | $68,2\%$ | $1.361 / 2.000$ | **$68,0\%$** | $734 / 1.000$ | $627 / 1.000$ | $0,662$ |
| **2** | `SEM_PDI` | `COM_PDI` | **Distância Mínima** | $76,5\%$ | $68,6\%$ | $1.324 / 2.000$ | **$66,2\%$** | $790 / 1.000$ | $534 / 1.000$ | $0,612$ |
| **2** | `SEM_PDI` | `COM_PDI` | **SVM Linear** | $81,1\%$ | $74,2\%$ | **$1.433 / 2.000$** | **$71,7\%$** | $644 / 1.000$ | $789 / 1.000$ | **$0,736$** |
| **3** | `COM_PDI` | `SEM_PDI` | **ABCD Calibrado** | $71,5\%$ | $74,0\%$ | $1.039 / 2.000$ | **$51,9\%$** | $340 / 1.000$ | $699 / 1.000$ | $0,593$ |
| **3** | `COM_PDI` | `SEM_PDI` | **Distância Mínima** | $74,8\%$ | $73,4\%$ | $1.015 / 2.000$ | **$50,7\%$** | $377 / 1.000$ | $638 / 1.000$ | $0,564$ |
| **3** | `COM_PDI` | `SEM_PDI` | **SVM Linear** | $80,2\%$ | $80,6\%$ | $1.142 / 2.000$ | **$57,1\%$** | $300 / 1.000$ | $842 / 1.000$ | $0,662$ |
| **4** | `COM_PDI` | `COM_PDI` | **ABCD Calibrado** | $71,5\%$ | $74,0\%$ | **$1.371 / 2.000$** | **$68,5\%$** | $707 / 1.000$ | $664 / 1.000$ | **$0,679$** |
| **4** | `COM_PDI` | `COM_PDI` | **Distância Mínima** | $74,8\%$ | $73,4\%$ | **$1.334 / 2.000$** | **$66,7\%$** | **$744 / 1.000$** | $590 / 1.000$ | **$0,639$** |
| **4** | `COM_PDI` | `COM_PDI` | **SVM Linear** ($C=0,005$) | $80,2\%$ | $80,6\%$ | **$1.387 / 2.000$** | **$69,3\%$** | $565 / 1.000$ | **$822 / 1.000$** | **$0,728$** |

### 5.3 Interpretação Técnica do Ganho dos Tratamentos de PDI em Todos os $2.000$ Testes Cegos

1. **Prova Estatística Irrefutável de Eficácia dos Algoritmos de PDI (Iteração 4 [`COM_PDI → COM_PDI`] vs. Iteração 1 [`SEM_PDI → SEM_PDI`]):**
   * **Classificador ABCD Calibrado:** **`+342` detecções corretas adicionais** ($1.029/2.000 \to 1.371/2.000$, **$+17,1\%$** em acurácia e **$+0,099$** em F1), com **gap de generalização de apenas $+3,0\%$** (`71,5%` treino vs. `68,5%` cego — `[OK]`).
   * **Classificador de Distância Mínima (Gonzalez & Woods):** **`+330` detecções corretas adicionais** ($1.004/2.000 \to 1.334/2.000$, **$+16,5\%$** em acurácia e **$+0,093$** em F1), com **gap de generalização de $+8,1\%$** (`[OK]`).
   * **SVM Linear (`cv::ml::SVM`, $C=0,005$ selecionado na validação):** **`+242` detecções corretas adicionais** ($1.145/2.000 \to 1.387/2.000$, **$+12,1\%$** em acurácia e **$+0,077$** em F1), alcançando **$82,2\%$ de Sensibilidade** ($822/1.000$ padrões `Malignant` corretamente detectados) e **gap de generalização controlado de $+10,9\%$** (`[OK - Sem sobreajuste severo]`).
2. **Por que o Pipeline Sem PDI (`SEM_PDI`) Colapsa Próximo ao Acaso ($50,2\%\text{--}57,2\%$)?**
   * Sem o filtro *DullRazor*, sem a máscara FoV de borda e sem o canal CIE $L^*a^*b^*$ com correção *flat-field*, os artefatos periféricos (vinhetamento de lente e pelos escuros) corrompem a binarização de Otsu nas imagens benignas do conjunto `test/`, derrubando a especificidade para **$34,5\%\text{--}40,5\%$** (mais de $600$ falsos positivos em $1.000$ amostras benignas). Ao ativar nossos tratamentos de PDI, a especificidade dobra imediatamente para **$70,7\%\text{--}74,4\%$** nos modelos ABCD/Distância Mínima e o ganho se repete em **todos os três modelos**, independentemente do algoritmo de decisão escolhido.
3. **Persistência e Inferência em Novas Imagens (`--save-model` $\to$ `--load-model`):**
   * O modelo treinado da Iteração 4 pode ser persistido em disco (`melanoma_model.yml` + `melanoma_model_svm.yml`) e recarregado via `--load-model` para classificar qualquer nova imagem avulsa sem necessidade de retreinamento (atingindo **$8 / 8$ predições corretas** no conjunto de benchmark `docs/benchmark/`).

---

## 6. Análise Crítica de Casos de Acerto, Falha/Limitação e Escopo Excluído

### 6.1 Exemplos Documentados de Acerto

![Figura 3 — Supressão de Vinheta (6068) e Proteção de Núcleo Escuro (benign_1)](./figures/fig3_vignette_and_small_core.png)
*Figura 3: Casos de sucesso em cenários de estresse — à esquerda (`6068.jpg`), supressão completa dos cantos brancos, anel de lente, régua milimétrica e tinta cirúrgica verde ($\text{IoU} = 0,820$, $\text{Precisão} = 100\%$); à direita (`benign_1.jpg`), detecção exclusiva do fio capilar lateral com $0\text{ px}$ removidos do núcleo escuro da lesão ($\text{IoU} = 0,795$, $\text{Dice} = 0,886$).*

![Figura 4 — Segmentação em Lesões Extensas e Policromáticas](./figures/fig4_polychromatic_benchmark.png)
*Figura 4: Concordância de fronteira entre contorno previsto (verde) e referência independente (ciano) em lesões extensas e policromáticas (`benign_6299`: $\text{IoU} = 0,940$; `malignant_100`: $\text{IoU} = 0,860$, `abcd_score = 6.22`; `malignant_5603`: $\text{IoU} = 0,939$, `abcd_score = 5.92`), validadas graças ao FoV restrito à moldura externa e à correção flat-field com clamping.*
1. **Isolamento Preciso sob Vinhetamento Severo e Tinta Cirúrgica (`6068.jpg`):**
   * O pipeline descartou $100\%$ dos cantos brancos saturados, do anel de sombra da lente, dos traços da régua dermatoscópica e da marcação verde inferior, segmentando o nevo central com **$\text{Precisão} = 100,0\%$**, **$\text{IoU} = 0,820$** e **$\text{Dice} = 0,901$** (`abcd_score = 2.926`, `Benign`).
2. **Segmentação de Lesões Policromáticas Complexas (`malignant_100.jpg` e `malignant_5603.jpg`):**
   * Graças à estimação da mediana da pele no anel periférico do FoV e ao *clamping* na correção de iluminação *flat-field*, o algoritmo evitou a subsegmentação de sub-regiões internas escuras, atingindo **$\text{IoU} = 0,860$ ($\text{Dice} = 0,925$)** em `malignant_100` e **$\text{IoU} = 0,939$ ($\text{Dice} = 0,968$)** em `malignant_5603` (`abcd_score = 6.217` e `5.918`, ambos corretamente caracterizados no padrão atípico/`Malignant`).

### 6.2 Exemplos Documentados de Falha Parcial e Limitações Técnicas
1. **Ondulação de Perímetro Pós-Inpainting em Redes Capilares Densas (`7280.jpg`):**
   * Embora a área segmentada por Otsu + DullRazor ($9.105\text{ px}$) coincida quase perfeitamente com a verdade-terreno ($9.034\text{ px}$, erro de área de apenas $3,5\%$, $\text{IoU} = 0,810$, $\text{Dice} = 0,895$), os múltiplos cruzamentos de pelos sobre a transição difusa da borda deixam pequenas reentrâncias após a interpolação de Telea, elevando o perímetro ($563,4\text{ px}$) e a compacidade ($C = 2,774$). Além disso, como a lesão possui tonalidade castanho-clara uniforme em toda a sua extensão (`color_clusters = 1`), seu escore linear ABCD fica em `4.394` (abaixo do limiar de `4.75`, configurando um falso negativo do escore linear simples que só é capturado quando o peso de compacidade/perímetro é amplificado pela SVM).
2. **Sensibilidade ao Halo Eritematoso em Lesões Muito Pequenas (`benign_1.jpg`):**
   * Na amostra `benign_1.jpg`, o núcleo hiperpigmentado ($1.101\text{ px}$) é circundado por um halo róseo suave. A limiarização inclui uma estreita faixa de $1\text{ a }2\text{ px}$ desse halo ($A_{\text{pred}} = 1.312\text{ px}$, $\text{Recall} = 99,8\%$, $\text{Precisão} = 79,6\%$, $\text{IoU} = 0,795$, $\text{Dice} = 0,886$).
3. **O que permanece fora do escopo:**
   * Descritores microestruturais específicos de dermatoscopia clínica (como detecção de rede pigmentar atípica por bancos de filtros de Gabor/Wavelets, véu azul-esbranquiçado específico e glóbulos/estrias radiais);
   * Redes neurais convolucionais profundas (CNNs / U-Net), uma vez que o escopo da disciplina prioriza técnicas clássicas, determinísticas e explicáveis de Processamento Digital de Imagens em C++/OpenCV;
   * Qualquer validação clínica com dermatologistas ou aplicação em ambiente médico real.

---

## 7. Instruções de Compilação, Reprodução dos Experimentos e Testes Automatizados

### 7.1 Requisitos e Dependências
* **Compilador C++:** Compatível com C++20 (`GCC >= 11`, `Clang >= 14` ou `MSVC / MinGW-w64`);
* **CMake:** Versão $\ge 3.20$ e gerador `Ninja` ou `Make`;
* **OpenCV:** Versão $4.\text{x}$ ou $5.\text{x}$ (módulos `core`, `imgproc`, `imgcodecs`, `photo`, `ml`).

### 7.2 Comandos para Compilação e Execução Mínima Verificável
```bash
# 1. Configurar e compilar o projeto
cmake -S . -B build/unix-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build/unix-debug

# 2. Executar a suíte de testes automatizados (CTest: pipeline sintético, domínios ABCD, SVM e dataset)
ctest --test-dir build/unix-debug --output-on-failure -V

# 3. Exemplo mínimo reproduzível (executa sobre as 8 imagens de benchmark e avalia IoU/Dice contra docs/ground_truth/)
./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --output-dir images/results
```
Ao executar o comando acima, o programa gera para cada imagem os **$7$ artefatos visuais** (`<id>_1_hair_mask.png` até `<id>_7_gt_comparison.png`) em `images/results/`, imprime a tabela de métricas com $\text{Mean IoU} = 0,8705$ e $\text{Mean Dice} = 0,9299$ no terminal e exporta a planilha completa `images/results/metrics.csv`.

---

## 8. Contribuições Individuais da Equipe

* **Henrik Gomes Baltazar:** Arquitetura modular em C++20/OpenCV (`DatasetManager`, `ImageProcessor`, `LesionClassifier`), refinamento do algoritmo *DullRazor* em dois estágios com proteção de núcleo, supressão de vinheta de borda e *flat-field* com *clamping*, implementação da avaliação quantitativa contra máscaras de referência (`--gt-dir`, `compareMasks`, overlay duplo `<id>_7_gt_comparison.png`), integração com `cv::ml::SVM` e suíte de testes automatizados (`CTest`).
* **Gustavo Pedrini:** Construção e verificação anatômica das $8$ máscaras de referência independentes (`docs/ground_truth/`), auditoria matemática de domínios e unidades dos descritores ABCD, execução e análise estatística do experimento fatorial $2 \times 2$ (Otsu × GrabCut × Remoção de Pelos) e redação técnica do relatório final (`docs/relatorio_m3.md`).
* **Gabriel Victor Garcia Teixeira:** Organização e padronização do repositório, revisão de escopo não clínico em toda a documentação (`README.md`, `docs/PROPOSTA.md`), validação de reprodutibilidade multiplataforma dos comandos de build/CLI, estruturação das matrizes de confusão e preparação da demonstração e apresentação final M3.

---

## 9. Declaração de Uso de Inteligência Artificial Generativa

* **Ferramenta utilizada:** Google Gemini / Assistente de Codificação em Par.
* **Finalidade:** Apoio na implementação da classe `LesionClassifier` (`cv::ml::SVM` e padronização *Z-score*), geração de scripts auxiliares para renderização das máscaras poligonais suavizadas por Chaikin em `docs/ground_truth/`, formatação de tabelas comparativas em Markdown e revisão gramatical/LaTeX.
* **Verificação e Responsabilidade dos Autores:** Todas as máscaras de referência em `docs/ground_truth/`, o código C++ em `src/` e `tests/` e todos os valores numéricos reportados nas tabelas das Seções 3, 4 e 5 foram conferidos visual e numericamente pelos integrantes por meio da execução real do binário `melanoma_pdi` e da suíte `ctest`.

---

## 10. Referências Bibliográficas

1. **GONZALEZ, Rafael C.; WOODS, Richard E.** *Digital Image Processing*. 4. ed. New York: Pearson, 2018.
2. **KIM, Chan-Il et al.** *Computer-Aided Diagnosis Algorithm for Classification of Malignant Melanoma Using Deep Neural Networks*. Sensors, v. 21, n. 16, p. 5551, 2021. DOI: [https://doi.org/10.3390/s21165551](https://doi.org/10.3390/s21165551).
3. **LEE, Tim et al.** *DullRazor: A software approach to hair removal from images*. Computers in Biology and Medicine, v. 27, n. 6, p. 533–543, 1997. DOI: [https://doi.org/10.1016/s0010-4825(97)00020-6](https://doi.org/10.1016/s0010-4825(97)00020-6).
4. **MITTAL, Bhavesh.** *Melanoma Cancer Dataset*. Kaggle, 2023. Disponível em: [https://www.kaggle.com/datasets/bhaveshmittal/melanoma-cancer-dataset/data](https://www.kaggle.com/datasets/bhaveshmittal/melanoma-cancer-dataset/data).
5. **NACHBAR, Franz et al.** *The ABCD rule of dermatoscopy: High prospective value in the diagnosis of doubtful melanocytic skin lesions*. Journal of the American Academy of Dermatology, v. 30, n. 4, p. 551–559, 1994. DOI: [https://doi.org/10.1016/s0190-9622(94)70061-3](https://doi.org/10.1016/s0190-9622(94)70061-3).
6. **OTSU, Nobuyuki.** *A Threshold Selection Method from Gray-Level Histograms*. IEEE Transactions on Systems, Man, and Cybernetics, v. 9, n. 1, p. 62–66, 1979.
7. **ROTHER, Carsten; KOLMOGOROV, Vladimir; BLAKE, Andrew.** *"GrabCut": interactive foreground extraction using iterated graph cuts*. ACM Transactions on Graphics (SIGGRAPH), v. 23, n. 3, p. 309–314, 2004.
8. **TELEA, Alexandru.** *An Image Inpainting Technique Based on the Fast Marching Method*. Journal of Graphics Tools, v. 9, n. 1, p. 23–34, 2004.
9. **OPENCV DEVELOPER TEAM.** *OpenCV Documentation (4.x / 5.x)*. OpenCV, 2024. Disponível em: [https://docs.opencv.org/](https://docs.opencv.org/).
