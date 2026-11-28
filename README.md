# Segmentação e Caracterização Morfológica e Cromática (ABCD) de Lesões Cutâneas em Imagens Dermatoscópicas

**Processamento Digital de Imagens (PDI) — 2026-02 — Grupo 09**  
**Estágio Atual:** Etapa M3 (Marco Final Concluído) — Avaliação Quantitativa contra Verdade-Terreno Independente, Auditoria de Descritores ABCD e Reconhecimento Experimental de Padrões em 3 Vias

> **⚠️ Declaração de Escopo Estritamente Não Clínico:**  
> Este software possui finalidade **exclusivamente acadêmica e experimental na área de Processamento Digital de Imagens (PDI)**. O objetivo do projeto é o isolamento espacial (segmentação) e a caracterização geométrica e cromática de regiões de interesse baseadas na regra ABCD em fotografias dermatoscópicas digitais. Os resultados produzidos **não constituem diagnóstico médico de melanoma nem decisão clínica**.

---

## Integrantes
* **Gabriel Victor Garcia Teixeira**
* **Gustavo Pedrini**
* **Henrik Gomes Baltazar**

---

## Problema Investigado

O problema investigado consiste na **segmentação espacial e na caracterização quantitativa geométrica e cromática (ABCD) de lesões cutâneas** a partir de imagens dermatoscópicas digitais brutas ($224 \times 224$ pixels).

O desafio central sob a ótica de Processamento Digital de Imagens (PDI) reside em tratar matrizes de pixels frequentemente degradadas por artefatos físicos — como pelos escuros sobrepostos, anéis de vinhetamento da lente do dermatoscópio, escalas milimétricas impressas, marcações cirúrgicas em tinta e transições graduais de cor com a pele adjacente — para:
1. Isolar com precisão a máscara binária e o contorno vetorial da Região de Interesse (ROI), avaliando a qualidade da segmentação por métricas de sobreposição espacial (**$\text{IoU}$ / Jaccard** e **$\text{Dice}$**) contra máscaras de referência (*ground-truth*);
2. Extrair descritores matemáticos auditados e invariantes de **Assimetria (A)**, **Irregularidade de Borda (B)**, **Variação Cromática interna à ROI (C)** e **Dimensões/Elipse Ajustada (D)**;
3. Fechar o fluxo de processamento avaliando o poder discriminatório desses descritores na separação experimental de padrões regulares (`Benign`) e atípicos (`Malignant`) em partições estritamente separadas de treino, validação e teste cego.

---

## Objetivo Geral e Escopo Concluído
Desenvolver e avaliar experimentalmente um pipeline completo de Processamento Digital de Imagens (PDI) em C++20 e OpenCV que realize a remoção morfológica de pelos, supressão de vinhetamento, segmentação comparativa (Otsu vs. GrabCut), extração de descritores ABCD e reconhecimento supervisionado de padrões (`ABCD Calibrado`, `Distância Mínima` e `cv::ml::SVM` Linear), gerando artefatos visuais intermediários, sobreposições com máscaras de referência e relatórios tabulares (`metrics.csv` e `classification_iterations.csv`).

### Entradas e Saídas Previstas
* **Entradas:**
  * Imagens coloridas dermatoscópicas RGB (`.jpg`, `.jpeg`, `.png` ou `.bmp`; padrão $224 \times 224 \times 3$ px) informadas individualmente (`--image`), em pasta (`--input-dir`) ou via diretório completo `train/` + `test/` (`--dataset`);
  * Máscaras binárias de referência opcionais (`--gt-mask` ou `--gt-dir`, padrão `<id>_gt.png`) para cálculo automático de $\text{IoU}$/$\text{Dice}$.
* **Saídas:**
  * Até **$7$ imagens PNG intermediárias e finais** por amostra (`<id>_1_hair_mask.png` a `<id>_7_gt_comparison.png`);
  * Planilha **`metrics.csv`** ($40$ colunas) com descritores ABCD, predição de padrão e métricas espaciais;
  * No modo `--evaluate-classifier`: tabela comparativa das $4$ iterações em 3 vias no terminal, arquivo `classification_iterations.csv` e modelo persistido opcionalmente em `.yml` (`--save-model`).

---

## Tecnologias e Dependências
* **Linguagem:** C++20 (`GCC >= 11`, `Clang >= 14` ou `MinGW-w64 / GCC 15`);
* **Build e Testes:** CMake $\ge 3.20$, Ninja (ou Make) e `CTest`;
* **Visão Computacional e ML:** OpenCV $4.\text{x}$ ou $5.\text{x}$ (módulos `core`, `imgproc`, `imgcodecs`, `photo`, `ml`);
* **Automação de Dados:** Bash (`scripts/download_dataset.sh`) e PowerShell (`scripts/download_dataset.ps1`).

---

## Arquitetura do Pipeline Implementado (Etapa M3)

A solução computacional implementada nos módulos `melanoma::core::ImageProcessor` e `melanoma::core::LesionClassifier` executa um fluxo completo dividido em seis etapas sequenciais:

1. **Detecção e Remoção Morfológica de Pelos (`detectHairs` & `removeHairs`):**
   * Conversão para escala de cinza e aplicação da metodologia **DullRazor em dois estágios com proteção de núcleo**: extração de vales estreitos via **Black-Hat elíptico ($7 \times 7$)** combinada a filtragem de colinearidade direcional em **$8$ orientações** (elementos estruturantes lineares de $9\text{ px}$), preservando integralmente o interior escuro de lesões pequenas (`benign_1.jpg`) enquanto destaca fibras capilares (`7280.jpg`);
   * Filtragem topológica de componentes conexos (`cv::connectedComponentsWithStats`) sem preenchimento de laços fechados e dilatação elíptica suave ($3 \times 3$);
   * Reconstrução dérmica por meio do algoritmo de **Inpainting de Telea** (`cv::INPAINT_TELEA`, raio $3$), mantendo a imagem restaurada $100\%$ nítida fora da máscara de pelos, e suavização com **Filtro Bilateral** (`cv::bilateralFilter`) aplicada ao ramo de preparação do canal de segmentação. Pode ser desativada via `--no-inpaint` / `--no-bilateral` para experimentos comparativos.

2. **Supressão de Vinhetamento de Borda, Correção *Flat-Field* Limitada e Canal Perceptual (`createFieldOfViewMask` & `prepareSegmentationChannel`):**
   * Detecção automática da máscara de Campo de Visão (*Field of View* — FoV) excluindo regiões extremas ($I_{\text{gray}} < 28$ ou $I_{\text{gray}} > 240$) **apenas quando conectadas à moldura externa da imagem**, rejeitando cantos de vinheta sem perfurar núcleos escuros internos da lesão;
   * Estimação do tom da pele sadia no anel periférico do FoV e correção de iluminação (*flat-field*) com *clamping* ($I_{\text{bg}} \le m_{\text{skin}} + 14$), impedindo auto-atenuação em lesões extensas;
   * Suporte configurável (`--channel <lab|gray>`) para espaço **CIE $L^*a^*b^*$** (combinando luminância invertida $255 - L^*$ com cromaticidade $a^*, b^*$ e penalidade para tinta cirúrgica verde/azul) ou **Escala de Cinza invertida**.

3. **Segmentação Comparativa (`segmentOtsu` & `segmentGrabCut`):**
   * Suavização gaussiana ($5 \times 5$) e binarização automática pelo método de **Otsu** restrito aos pixels válidos do FoV (`--seg-method otsu`) ou refinamento iterativo por cortes em grafos via **GrabCut** (`--seg-method grabcut`).

4. **Pós-processamento Morfológico e Filtragem Topológica Central (`applyMorphologyAndFilter`):**
   * **Abertura Morfológica** (elemento elíptico $5 \times 5$) e **Fechamento Morfológico** (elemento elíptico $9 \times 9$);
   * **Seleção Ponderada de Componente Conexo Central** (`keepLargestConnectedComponent`) ponderando a área pela distância gaussiana ao centro da imagem;
   * **Preenchimento de Orifícios (`fillMaskHoles`)** via reconstrução do contorno externo principal.

5. **Extração Auditada de Características ABCD e Avaliação contra Verdade-Terreno (`extractFeatures`, `extractColorFeatures` & `compareMasks`):**
   * **A — Assimetria:** Translação exata do centroide para o centro do canvas e alinhamento pelos eixos principais de inércia ($\theta = \frac{1}{2}\operatorname{atan2}(2\mu_{11}, \mu_{20} - \mu_{02})$), reflexão biaxial (eixos maior e menor) via $\text{XOR}$ estritamente em $[0, 1]$, e cálculo dos **7 Momentos Invariantes de Hu** (`cv::HuMoments`);
   * **B — Irregularidade de Borda:** Compacidade de Polsby-Popper ($\frac{P^2}{4\pi A} \ge 1,0$), Circularidade ($\frac{4\pi A}{P^2} \in (0, 1]$), Solidez ($\frac{A}{A_{\text{hull}}} \in (0, 1]$) e **Variância Radial Normalizada** ($\ge 0,0$);
   * **C — Variação Cromática (restrita à máscara da lesão):** Média e desvio-padrão estritamente dentro da ROI segmentada nos espaços $BGR$, $L^*a^*b^*$ e $HSV$ ($\in [0, 255]$ — sendo $L^*a^*b^*$ e médias $BGR$ exportados ao CSV), além da contagem de **Clusters Cromáticos ABCD** ($\in \{1, \dots, 6\}$);
   * **D — Dimensões e Diâmetro:** Área ($A$), Perímetro ($P$), Diâmetro Equivalente ($\sqrt{4A/\pi}$), Razão de Aspecto e comprimentos dos **Eixos Maior e Menor** ($D_{\text{maj}} \ge D_{\text{min}}$) da elipse ajustada via `cv::fitEllipse`;
   * **Avaliação Espacial (`--gt-dir` / `--gt-mask`):** Cálculo automático de **$\text{IoU}$ (Jaccard)**, **$\text{Dice}$**, **Precisão**, **Recall** e **Erro Relativo de Área** contra máscaras de referência (`docs/ground_truth/`), gerando o overlay duplo `<id>_7_gt_comparison.png` (Verde = contorno previsto; Ciano = verdade-terreno).

6. **Reconhecimento e Classificação Experimental de Padrões em 3 Vias (`LesionClassifier`):**
   * Comparação controlada de três classificadores sobre o vetor de $20$ atributos ABCD: **ABCD Calibrado** (limiar $\tau^*$ otimizado na validação), **Distância Mínima** (vetores protótipos médios padronizados por *Z-score*) e **`cv::ml::SVM` Linear** (regularização $C$ selecionada na validação);
   * Execução sob protocolo estrito de divisão em **3 vias** (**Treino** / **Validação** / **Teste Cego** em `test/`), com isolamento `BlindFeatureSample`, auditoria por hash FNV-1a 64-bit, controle negativo de permutação de rótulos (`std::mt19937(42)`) e persistência em `.yml` (`--save-model` / `--load-model`).

---

## Conjunto de Dados e Benchmark de Verdade-Terreno

* **Origem e Condições de Uso do Acervo Completo:** [*Melanoma Cancer Dataset* (Kaggle — Bhavesh Mittal, 2023)](https://www.kaggle.com/datasets/bhaveshmittal/melanoma-cancer-dataset/data), público para uso acadêmico e pesquisa científica (derivado de acervos públicos ISIC). O dataset completo não é versionado no Git; utilize `./scripts/download_dataset.sh` (Linux/macOS) ou `.\scripts\download_dataset.ps1` (Windows).
* **Composição Validada (`DatasetManager`):** Total de **$13.879$ imagens** dermatoscópicas ($224 \times 224$ pixels, RGB, `.jpg`):
  * `train/Benign`: $6.289$ imagens | `train/Malignant`: $5.590$ imagens
  * `test/Benign`: $1.000$ imagens | `test/Malignant`: $1.000$ imagens
* **Benchmark Integrado com Máscaras de Referência (`docs/benchmark/` e `docs/ground_truth/`):**
  O repositório inclui $8$ imagens representativas em `docs/benchmark/` (`6068.jpg`, `7280.jpg`, `benign_1.jpg`, `benign_100.jpg`, `benign_6299.jpg`, `benign_6300.jpg`, `malignant_100.jpg`, `malignant_5603.jpg`) pareadas com suas respectivas **máscaras binárias de referência** em `docs/ground_truth/<id>_gt.png`, permitindo reproduzir imediatamente os experimentos de segmentação sem baixar o acervo completo. *(Nota: por incluir amostras que orientaram calibrações do pipeline e máscaras anotadas pela própria equipe, essa avaliação de segmentação possui caráter exploratório/diagnóstico.)*

---

## Resultados Consolidados (Etapa M3)

### 1. Segmentação vs. Verdade-Terreno ($N = 8$, Avaliação Exploratória)
| Configuração Testada | Mean $\text{IoU}$ | Mean $\text{Dice}$ | Erro Médio de Área |
| :--- | :---: | :---: | :---: |
| **Otsu + Sem Pelos (`--no-inpaint`)** | **$0,8752$** | **$0,9327$** | $9,64\%$ |
| **Otsu + Com Remoção de Pelos (Padrão)** | $0,8705$ | $0,9299$ | **$9,23\%$** |
| **GrabCut + Com Remoção de Pelos (`--seg-method grabcut`)** | $0,8657$ | $0,9264$ | $11,50\%$ |
| **Baseline / Ablação: Gray Sem Vinheta (`--channel gray --no-vignette-filter`)** | $0,8518$ | $0,9192$ | $11,87\%$ |
| **GrabCut + Sem Pelos (`--seg-method grabcut --no-inpaint`)** | $0,8455$ | $0,9125$ | $15,82\%$ |

> Destaque: na amostra densamente pilosa `7280.jpg`, a remoção de pelos eleva o $\text{IoU}$ do GrabCut de $0,615$ para **$0,767$** ($+15,2$ p.p.) e reduz o erro de área do Otsu para **$3,5\%$** ($\text{IoU} = 0,810$). Na lesão pequena `benign_1.jpg`, a proteção de núcleo preserva $100\%$ da área pigmentada ($\text{IoU} = 0,795$ antes e após inpainting).

### 2. Classificação Cega em 3 Vias ($N = 4.000$: $1.500$ Treino / $500$ Validação / $2.000$ Teste Cego = $100\%$ de `test/`)
| Iteração (Treino+Val $\to$ Teste Cego) | Modelo | Acertos Cego ($/2.000$) | Taxa Cego | `Benign` ($/1.000$) | `Malignant` ($/1.000$) | F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Iter. 1 (`SEM_PDI` $\to$ `SEM_PDI`)** | ABCD Calibrado | $1.029 / 2.000$ | $51,4\%$ | $360$ | $669$ | $0,579$ |
| **Iter. 1 (`SEM_PDI` $\to$ `SEM_PDI`)** | Distância Mínima | $1.004 / 2.000$ | $50,2\%$ | $405$ | $599$ | $0,546$ |
| **Iter. 1 (`SEM_PDI` $\to$ `SEM_PDI`)** | SVM Linear | $1.145 / 2.000$ | $57,2\%$ | $345$ | $800$ | $0,652$ |
| **Iter. 2 (`SEM_PDI` $\to$ `COM_PDI`)** | SVM Linear | **$1.433 / 2.000$** | **$71,7\%$** | $644$ | $789$ | **$0,736$** |
| **Iter. 4 (`COM_PDI` $\to$ `COM_PDI`)** | ABCD Calibrado | $1.371 / 2.000$ | $68,5\%$ | $707$ | $664$ | $0,679$ |
| **Iter. 4 (`COM_PDI` $\to$ `COM_PDI`)** | Distância Mínima | $1.334 / 2.000$ | $66,7\%$ | **$744$** | $590$ | $0,639$ |
| **Iter. 4 (`COM_PDI` $\to$ `COM_PDI`)** | SVM Linear ($C=0,005$) | $1.387 / 2.000$ | $69,3\%$ | $565$ | **$822$** | $0,728$ |

> Controle negativo (*anti-peeking* com rótulos de treino embaralhados via `std::mt19937(42)`): $1.042 / 2.000$ ($52,1\%$), confirmando ausência de vazamento. A comparação completa (incluindo Iteração 3 e análise do comportamento da Iteração 2 vs. 4) está detalhada na Seção 6 de [`docs/relatorio_m3.md`](./docs/relatorio_m3.md).

---

## Organização do Repositório

~~~text
melanoma-pdi/
├── CMakeLists.txt              # Configuração CMake para C++20, OpenCV (core/imgproc/imgcodecs/photo/ml) e 4 testes CTest
├── README.md                   # Documentação principal e guia de reprodução do projeto
├── .gitignore                  # Arquivos e pastas ignorados pelo controle de versão
├── scripts/
│   ├── download_dataset.sh     # Script Linux/macOS para download e extração do dataset Kaggle
│   └── download_dataset.ps1    # Script Windows (PowerShell) para download e extração do dataset
├── docs/
│   ├── PROPOSTA.md             # Documento histórico da proposta M1 (com nota de consolidação final)
│   ├── revisao_m1_plano_m2.md  # Rastreabilidade do feedback M1 e protocolo M2
│   ├── relatorio_m2.md         # Relatório técnico parcial da Etapa M2
│   ├── relatorio_m3.md         # Relatório técnico final da Etapa M3 (12 seções completas)
│   ├── benchmark/              # 8 imagens dermatoscópicas de benchmark (casos típicos e difíceis com pelos/vinheta)
│   ├── figures/                # Figuras compostas dos experimentos e casos de sucesso/falha (fig1 a fig4)
│   ├── ground_truth/           # 8 máscaras binárias de referência (<id>_gt.png)
│   ├── 6068.jpg                # Amostra com vinhetamento de lente e marcação cirúrgica verde
│   └── 7280.jpg                # Amostra com densa cobertura de pelos cruzados
├── images/
│   ├── input/                  # Diretório para o dataset completo extraído (train/ e test/)
│   └── results/                # Artefatos visuais gerados (*_1_hair_mask.png a *_7_gt_comparison.png) e metrics.csv
├── src/
│   ├── main.cpp                # Interface CLI da aplicação (Etapa M3)
│   ├── io/
│   │   ├── DatasetManager.hpp  # Declarações de inspeção, listagem e leitura do dataset
│   │   └── DatasetManager.cpp  # Implementação do gerenciamento de dados
│   └── core/
│       ├── ImageProcessor.hpp  # Declarações do pipeline de PDI, estruturas ABCD e avaliação IoU/Dice
│       ├── ImageProcessor.cpp  # Implementação de DullRazor, FoV, Otsu/GrabCut, morfologia e features ABCD
│       ├── LesionClassifier.hpp# Declarações de ABCD Calibrado, Distância Mínima e cv::ml::SVM
│       └── LesionClassifier.cpp# Implementação de Z-score, classificadores, persistência .yml e auditoria FNV-1a
└── tests/
    └── test_dataset_io.cpp     # Suíte CTest (pipeline sintético, modos de falha, integridade e smoke test)
~~~

---

## Instruções de Compilação e Execução Reprodutível

### 1. Compilação

#### Linux / macOS
~~~bash
cmake -S . -B build/unix-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build/unix-debug
~~~

#### Windows (PowerShell + MinGW/Ninja)
> **Nota para Windows:** O `CMakeLists.txt` copia as DLLs do OpenCV para o diretório dos executáveis. Caso execute fora da IDE (CLion), garanta que as pastas `bin` do MinGW (`libstdc++-6.dll`, `libgcc_s_seh-1.dll`, `libwinpthread-1.dll`) e do OpenCV estejam no `$env:PATH`.
~~~powershell
cmake -S . -B build/win-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build/win-debug
~~~

### 2. Execução da Aplicação (CLI)
~~~text
Uso: ./build/unix-debug/melanoma_pdi [opcoes]   # No Windows: .\build\win-debug\melanoma_pdi.exe

Opcoes disponiveis:
  --image <path>             Processa uma unica imagem especifica
  --input-dir <path>         Processa todas as imagens encontradas no diretorio informado
  --dataset <path>           Caminho para a raiz do dataset (padrao: images/input)
  --samples <n>              Numero de amostras por classe ao ler o dataset (padrao: 2)
  --output-dir <path>        Diretorio para salvar saidas e artefatos (padrao: images/results)
  --gt-mask <path>           Mascara de referencia independente (ground-truth) para --image
  --gt-dir <path>            Diretorio com mascaras de referencia (<id>_gt.png) para avaliacao IoU/Dice
  --channel <lab|gray>       Canal para segmentacao (padrao: lab)
  --seg-method <otsu|grabcut> Metodo de segmentacao da lesao (padrao: otsu)
  --no-inpaint               Desativa a remocao de pelos (util para experimentos comparativos)
  --no-bilateral             Desativa o filtro bilateral pos-inpainting
  --no-vignette-filter       Desativa a supressao de vinhetamento e correcao de iluminacao
  --evaluate-classifier      Executa 4 iteracoes (Treino / Validacao / Teste Cego) COM vs SEM PDI
  --save-model <path.yml>    Salva o modelo treinado da Iteracao 4 (COM PDI) para uso em novas imagens
  --load-model <path.yml>    Carrega modelo salvo (.yml) para predizer novas imagens via --image/--input-dir
  --csv <path>               Caminho do arquivo CSV de metricas (padrao: <output-dir>/metrics.csv)
  -h, --help                 Exibe a mensagem de ajuda
~~~

#### Exemplos Práticos de Reprodução (Experimentos da Etapa M3):

* **1. Exemplo Mínimo Reprodutível — Avaliar o benchmark de 8 imagens contra `docs/ground_truth/`:**
  *(Não requer download do dataset completo; atinge $\text{Mean IoU} = 0,8705$ e $\text{Mean Dice} = 0,9299$ em $\sim 1,1\text{ s}$)*
  ~~~bash
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --output-dir images/results/exp_otsu_inpaint
  ~~~

* **2. Experimento Fatorial $2 \times 2$ + Ablação (Otsu vs. GrabCut $\times$ Com vs. Sem Pelos + Baseline Gray):**
  ~~~bash
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --no-inpaint --output-dir images/results/exp_otsu_no_inpaint
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --seg-method grabcut --output-dir images/results/exp_grabcut_inpaint
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --seg-method grabcut --no-inpaint --output-dir images/results/exp_grabcut_no_inpaint
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --channel gray --no-vignette-filter --output-dir images/results/exp_gray_no_vignette
  ~~~

* **3. Experimento em 4 Iterações Intercaladas (3 Vias: Treino / Validação / Teste Cego + Salvamento do Modelo):**
  *(Requer dataset baixado via `./scripts/download_dataset.sh` ou `.\scripts\download_dataset.ps1`; gera `classification_iterations.csv` e o modelo `.yml`)*
  ~~~bash
  ./build/unix-debug/melanoma_pdi --dataset images/input --samples 1000 --evaluate-classifier --save-model images/results/melanoma_model.yml --output-dir images/results/exp_4iter
  ~~~

* **4. Inferência em Novas Imagens Carregando o Modelo Treinado (`--load-model`):**
  *(Utiliza o modelo `.yml` gerado previamente pelo Exemplo 3)*
  ~~~bash
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --load-model images/results/melanoma_model.yml --output-dir images/results/pred_benchmark
  ~~~

---

## Saídas e Artefatos Gerados

Para cada imagem processada, o sistema salva automaticamente até **$7$ artefatos visuais** no diretório de saída (`images/results/`), permitindo inspecionar passo a passo o pipeline e a concordância com a verdade-terreno:

1. `<id>_1_hair_mask.png` — Máscara binária das fibras capilares detectadas pelo filtro DullRazor em dois estágios;
2. `<id>_2_inpainted.png` — Imagem colorida restaurada após a remoção de pelos via Inpainting de Telea;
3. `<id>_3_channel.png` — Canal perceptual preparado com máscara FoV e correção de iluminação *flat-field*;
4. `<id>_4_raw_otsu.png` — Máscara binária bruta resultante da etapa de segmentação (Otsu ou GrabCut);
5. `<id>_5_final_mask.png` — Máscara final refinada após abertura, fechamento, seleção central e preenchimento de cavidades;
6. `<id>_6_contour_overlay.png` — Imagem pós-inpainting com o contorno final previsto demarcado em **verde**;
7. `<id>_7_gt_comparison.png` — *(Gerado quando há máscara de referência)* Sobreposição comparativa exibindo o contorno previsto pelo algoritmo em **verde** e o contorno da máscara de referência (*ground-truth*) em **ciano**.

Todas as medidas extraídas e auditadas são consolidadas em **`metrics.csv`** ($40$ colunas):
`image_id, split, label, area_px, perimeter_px, compactness, circularity, solidity, border_radial_var, equiv_diameter_px, major_axis_px, minor_axis_px, aspect_ratio, asymmetry_major, asymmetry_minor, asymmetry_index, hu1, hu2, color_clusters, lesion_mean_l, lesion_std_l, lesion_mean_a, lesion_std_a, lesion_mean_bstar, lesion_std_bstar, lesion_mean_b, lesion_mean_g, lesion_mean_r, abcd_score, predicted_pattern, gt_iou, gt_dice, gt_precision, gt_recall, gt_area_error, bbox_x, bbox_y, bbox_w, bbox_h, success`.

---

## Suíte de Testes Automatizados (CTest — $4$ Alvos)

~~~bash
ctest --test-dir build/unix-debug --output-on-failure -V   # No Windows: ctest --test-dir build/win-debug --output-on-failure -V
~~~

1. **`core_pipeline_test` (`--test-pipeline`):** Valida a detecção de pelos, a precisão de segmentação contra máscara sintética exata ($\text{IoU} = 0,9976$, $\text{Dice} = 0,9988$), os domínios matemáticos estritos de todos os descritores ABCD, treinamento/inferência cega (`BlindFeatureSample`), persistência `.yml` e hash FNV-1a;
2. **`failure_modes_test` (`--test-failures`):** Verifica tratamento seguro de situações de falha (imagem vazia, imagem uniforme sem lesão, `compareMasks` com matrizes vazias/incompatíveis/GT zerado, `loadModel` inexistente, `trainSvm` insuficiente e diretório inválido);
3. **`dataset_integrity` (`--test-dataset`):** Verifica a estrutura de diretórios e a contagem exata das $13.879$ imagens quando o dataset está presente;
4. **`pipeline_smoke_test` (`--test-processing`):** Valida o carregamento de matrizes OpenCV e extração estatística em lote quando o dataset está presente.

---

## Vídeos de Apresentação
* **Etapa M1:** [Assista no YouTube](https://youtu.be/oI2tWe0_nkA)
* **Etapa M2:** [Assista no YouTube](https://youtu.be/WFQrlgNkS1g)
* **Etapa M3:** Apresentação de resultados correspondente à atividade **M3-B** (link a ser adicionado após publicação).

---

## Documentação Técnica Completa e Fontes de Terceiros
* [**Relatório Técnico Final — Etapa M3 (`docs/relatorio_m3.md`)**](./docs/relatorio_m3.md) — Evolução M1 → M2 → M3, resposta ao parecer M2→M3, protocolo de verdade-terreno (`docs/ground_truth/`), justificativa de parâmetros, auditoria das $40$ colunas ABCD, experimento fatorial $2 \times 2$ + ablação, avaliação em 3 vias ($4.000$ imagens), análise de erros, conclusão e referências.
* [Relatório Técnico Parcial — Etapa M2 (`docs/relatorio_m2.md`)](./docs/relatorio_m2.md)
* [Revisão da Etapa M1 e Plano M2 (`docs/revisao_m1_plano_m2.md`)](./docs/revisao_m1_plano_m2.md)
* [Proposta Original — Etapa M1 (`docs/PROPOSTA.md`)](./docs/PROPOSTA.md)
* **Licenças de Terceiros:** OpenCV 4.x/5.x (Apache 2.0) e *Melanoma Cancer Dataset* (Kaggle — Bhavesh Mittal, 2023, uso acadêmico e pesquisa científica).

---

## Contribuições da Equipe
* **Henrik Gomes Baltazar:** Arquitetura C++20/OpenCV (`DatasetManager`, `ImageProcessor`, `LesionClassifier`), *DullRazor* em dois estágios com proteção de núcleo, supressão de vinheta FoV + *flat-field*, avaliação `compareMasks`, classificadores em 3 vias com persistência `.yml`, scripts de download e testes `CTest`.
* **Gustavo Pedrini:** Construção e revisão anatômica das $8$ máscaras de referência (`docs/ground_truth/`), auditoria matemática ABCD, experimento fatorial $2\times 2$ na segmentação, resposta ao parecer M1 e redação técnica dos relatórios (`docs/relatorio_m2.md`, `docs/relatorio_m3.md`).
* **Gabriel Victor Garcia Teixeira:** Estruturação inicial do repositório, `CMakeLists.txt`, `.gitignore`, implementação inicial do pipeline, padronização do escopo não clínico, validação multiplataforma (Windows/Linux) e preparação das apresentações.

*(Evidências detalhadas e rastreáveis na Seção 10 de [`docs/relatorio_m3.md`](./docs/relatorio_m3.md).)*

---

## Declaração de Uso de IA Generativa
* **Ferramenta:** Google Gemini (assistente de codificação e documentação em sessão local/IDE);
* **Finalidade:** Apoio na estruturação modular em C++20/OpenCV (`LesionClassifier`, `ImageProcessor`, `tests/test_dataset_io.cpp`), geração de scripts auxiliares de renderização poligonal suavizada por Chaikin para as máscaras em `docs/ground_truth/`, formatação de tabelas em Markdown/LaTeX e revisão textual;
* **Materiais modificados:** `src/core/*`, `src/main.cpp`, `tests/test_dataset_io.cpp`, `CMakeLists.txt`, `docs/ground_truth/*`, `docs/relatorio_m2.md`, `docs/relatorio_m3.md` e `README.md`;
* **Link da conversa:** Utilizada em sessões locais/IDE sem URL pública compartilhável;
* **Verificação:** Todo o código-fonte, os $4$ testes do `CTest`, as máscaras de referência em `docs/ground_truth/` e todos os resultados numéricos em `docs/relatorio_m3.md` foram compilados, executados, inspecionados visualmente e validados pelos integrantes do grupo.
