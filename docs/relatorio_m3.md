# Relatório Técnico Final — Etapa M3
## Segmentação e Caracterização Morfológica e Cromática (ABCD) de Lesões Cutâneas em Imagens Dermatoscópicas

**Disciplina:** Processamento Digital de Imagens (PDI) — 2026-02 — Grupo 09  
**Integrantes:** Gabriel Victor Garcia Teixeira, Gustavo Pedrini, Henrik Gomes Baltazar  
**Repositório:** [https://github.com/GabriellViictor/melanoma-pdi](https://github.com/GabriellViictor/melanoma-pdi)

> **⚠️ Declaração de Escopo Estritamente Não Clínico:**  
> Este projeto tem finalidade **exclusivamente acadêmica e experimental no domínio de Processamento Digital de Imagens (PDI)**. O objetivo do software é o **isolamento espacial (segmentação) e a extração de descritores matemáticos geométricos e cromáticos baseados na regra ABCD** em fotografias dermatoscópicas digitais, seguido de reconhecimento experimental de padrões de imagem. Os resultados, escores e classificações gerados **não constituem diagnóstico médico, triagem clínica real ou decisão terapêutica**.

---

## 1. Problema, Objetivos, Escopo Final e Evolução Longitudinal (M1 → M2 → M3)

### 1.1 Definição Técnica do Problema e Escopo Final Concluído
Fotografias dermatoscópicas digitais brutas $I(x,y) \in \mathbb{Z}_{256}^{224 \times 224 \times 3}$ apresentam degradações severas que impedem a extração direta de medidas geométricas e cromáticas:
1. **Oclusão por Fibras Capilares:** Pelos escuros sobrepostos cruzam a fronteira entre a pele sadia e a lesão (ex.: amostra `7280.jpg`), criando vales lineares de alta frequência que fragmentam a máscara binária ou distorcem o perímetro e a estatística cromática interna;
2. **Vinhetamento Óptico e Marcações Periféricas:** O anel circular da lente do dermatoscópio, cantos saturados, escalas milimétricas impressas e marcações em tinta cirúrgica verde/azul (ex.: amostra `6068.jpg`) enviesam o histograma global;
3. **Heterogeneidade Cromática e Núcleos Escuros Compactos:** Lesões pequenas de núcleo muito escuro (ex.: `benign_1.jpg`) podem ser falsamente detectadas como artefatos por filtros morfológicos largos, enquanto lesões policromáticas extensas (ex.: `malignant_100.jpg` e `malignant_5603.jpg`) apresentam múltiplas sub-regiões de luminância distinta.

**Escopo final efetivamente concluído:**
* **Entrada prevista:** Imagens dermatoscópicas digitais RGB (`.jpg`/`.png`/`.bmp`, padrão $224 \times 224$ px) — individualmente (`--image`), em diretório (`--input-dir`) ou via estrutura completa `train/` e `test/` (`--dataset`) — acompanhadas opcionalmente de máscaras binárias de referência (`--gt-mask` / `--gt-dir`).
* **Saída verificável gerada:**
  1. Até **$7$ artefatos visuais intermediários e finais por imagem** (`_1_hair_mask.png` a `_7_gt_comparison.png`);
  2. Planilha tabular **`metrics.csv`** com **$40$ colunas** contendo identificadores, descritores ABCD auditados, predição de padrão e métricas de sobreposição espacial (`gt_iou`, `gt_dice`, `gt_precision`, `gt_recall`, `gt_area_error`);
  3. Avaliação experimental comparativa entre três modelos de decisão (`ABCD Calibrado`, `Distância Mínima` e `SVM Linear`) com exportação de `classification_iterations.csv` e persistência do modelo treinado em `.yml` (`--save-model` / `--load-model`).

$$\text{Imagem Bruta} \longrightarrow \text{Remoção de Pelos e Vinheta} \longrightarrow \text{Segmentação da ROI} \longrightarrow \text{Extração de Descritores ABCD} \longrightarrow \text{Reconhecimento de Padrões}$$

### 1.2 Evolução Longitudinal M1 → M2 → M3 e Mudanças em Relação à Proposta
O projeto manteve continuidade no mesmo repositório público desde a proposta inicial, com evolução rastreável em três marcos:

| Marco | Foco e Entregas Consolidadas | Documentação de Referência | Principais Mudanças e Justificativas |
| :---: | :--- | :--- | :--- |
| **M1** | Delimitação do problema, inspeção visual inicial (`6068.jpg`, `7280.jpg`), escolha de C++/OpenCV e desenho conceitual do pipeline. | [`docs/PROPOSTA.md`](./PROPOSTA.md) | Texto original falava em "auxílio ao diagnóstico / segunda opinião clínica" e listava alternativas preliminares (*Watershed*, *SVM RBF*, *Random Forest*). |
| **M2** | Remoção do `.zip` do Git, scripts de download do dataset, implementação executável de `DatasetManager`, `ImageProcessor` e `CTest`, validação sintética (`IoU`/`Dice`) e experimentos de pré-processamento/segmentação. | [`docs/revisao_m1_plano_m2.md`](./revisao_m1_plano_m2.md) e [`docs/relatorio_m2.md`](./relatorio_m2.md) | Consolidação de código C++20/OpenCV real, substituição de arquivo compactado no Git por automação via scripts e definição de protocolo controlado. |
| **M3** | Benchmark independente de verdade-terreno (`docs/ground_truth/`), fatorial $2\times 2$ + ablação na segmentação, auditoria de $40$ colunas no CSV, módulo `LesionClassifier` em 3 vias ($4.000$ imagens), persistência `.yml` e testes de modos de falha. | **`docs/relatorio_m3.md`** e [`README.md`](../README.md) | **1.** Escopo fixado estritamente em PDI não clínico; **2.** `PROPOSTA.md` preservada como registro histórico com nota final de consolidação; **3.** Não adoção de *Watershed* e substituição de *SVM RBF* / *Random Forest* (`cv::ml::RTrees`) por três modelos interpretáveis e de menor variância (`ABCD Calibrado`, `Distância Mínima` e `SVM Linear` com seleção de $C$ na validação); **4.** Uso de $2.000$ amostras balanceadas de `train/` (`--samples 1000`: $1.500$ treino + $500$ validação) mantendo $100\%$ da partição oficial `test/` ($2.000$ imagens) para viabilizar execução rápida e balanceada em CPU comum. |

### 1.3 Rastreabilidade das Prioridades do Feedback Individualizado (M2 → M3)

| Prioridade Apontada no Parecer M2 → M3 | Ação Concreta Executada na Etapa M3 | Evidência Verificável no Repositório |
| :--- | :--- | :--- |
| **1. Fixar o objetivo como segmentação e caracterização de lesões, não diagnóstico médico.** | Título, cabeçalhos da CLI (`src/main.cpp`), `README.md` e este relatório foram reformulados para **Segmentação e Caracterização Morfológica e Cromática (ABCD) de Lesões Cutâneas** com declaração explícita de caráter não clínico; `docs/PROPOSTA.md` foi preservado como documento histórico da M1 com nota final atualizando o escopo consolidado. | [`README.md`](../README.md), [`src/main.cpp`](../src/main.cpp), [`docs/PROPOSTA.md`](./PROPOSTA.md#L208-L210) e Seção 1 deste documento. |
| **2. Obter ou construir um pequeno conjunto de máscaras de referência independentes (incluindo pelos e vinheta).** | Construído o benchmark de $8$ imagens em `docs/benchmark/` pareado com $8$ máscaras binárias de referência (`docs/ground_truth/<id>_gt.png`), cobrindo pelos densos (`7280`), vinheta e tinta cirúrgica (`6068`), lesão pequena escura com fio isolado (`benign_1`), nevos regulares (`benign_100`, `benign_6300`), lesão extensa (`benign_6299`) e lesões policromáticas atípicas (`malignant_100`, `malignant_5603`). | Diretórios `docs/benchmark/` e `docs/ground_truth/` + Seção 3.2 deste relatório. |
| **3. Comparar Otsu × GrabCut contra a MESMA máscara de referência, antes/depois da remoção de pelos, medindo Dice/IoU.** | Implementadas as flags `--gt-dir` e `--gt-mask` na CLI (`src/main.cpp`) e a geração automática do overlay duplo `<id>_7_gt_comparison.png` (Verde = previsto; Ciano = verdade-terreno). Executado experimento fatorial $2 \times 2$ completo ($\text{Otsu vs. GrabCut} \times \text{Com vs. Sem Remoção de Pelos}$) + ablação de canal/vinheta contra as mesmas máscaras em `docs/ground_truth/`. | `ImageProcessor::compareMasks`, `createGroundTruthComparisonOverlay` e Seção 5 deste relatório. |
| **4. Conferir domínio de cada descritor ABCD, unidades, definições e saída CSV; demonstrar correspondência às regiões segmentadas.** | Auditados e garantidos os domínios matemáticos estritos no código ($C \ge 1,0$; $\text{Circ} \in (0, 1]$; $\text{Solidez} \in (0, 1]$; $A_{\text{idx}} \in [0, 1]$; $D_{\text{maj}} \ge D_{\text{min}}$; cores restritas à máscara `finalMask`). Demonstrada correspondência numérica e visual direta entre as regiões segmentadas e todas as **$40$ colunas** do `metrics.csv`. | `src/core/ImageProcessor.cpp`, `tests/test_dataset_io.cpp` e Seção 4.3 deste relatório. |
| **5. Concluir fluxo com etapa de decisão/reconhecimento em partições separadas e produzir relatório final completo.** | Implementado o módulo `LesionClassifier` (`src/core/LesionClassifier.*`) com índice linear de complexidade ABCD, classificador de Distância Mínima e `cv::ml::SVM` Linear (padronização *Z-score* ajustada estritamente em treino e hiperparâmetros selecionados em validação, avaliados em partição cega `test/` via `--evaluate-classifier`). | `src/core/LesionClassifier.hpp`, `src/core/LesionClassifier.cpp` e Seção 6 deste relatório. |

---

## 2. Fundamentação Técnica e Fontes de Terceiros

### 2.1 Fundamentação Teórica das Etapas
* **Remoção Morfológica de Pelos (*DullRazor* + *Telea*):** Baseia-se no trabalho clássico de Lee et al. (1997), utilizando transformada *Black-Hat* morfológica e análise direcional para isolar vales escuros estreitos e alongados, seguida de interpolação via algoritmo de *Fast Marching* de Telea (2004). Na nossa implementação, o filtro é refinado em dois estágios com proteção de núcleo escuro compacto e filtragem topológica sem preenchimento de polígonos fechados.
* **Representação Perceptual CIE $L^*a^*b^*$ e Correção *Flat-Field*:** Separa luminância ($L^*$) de cromaticidade ($a^*$ verde–vermelho e $b^*$ azul–amarelo), permitindo acentuar pigmentação melanocítica enquanto penaliza marcações em tinta cirúrgica verde/azul (Gonzalez & Woods, 2018).
* **Segmentação por Otsu vs. Cortes em Grafos (*GrabCut*):** O método de Otsu (1979) maximiza a variância interclasses sobre o histograma válido do campo de visão; o *GrabCut* (Rother, Kolmogorov & Blake, 2004) modela frente e fundo por Misturas Gaussianas (GMM) e refina a fronteira por *Min-Cut/Max-Flow*.
* **Descritores Morfológicos/Cromáticos ABCD e Classificação:** Inspirados na regra ABCD de dermatoscopia (Nachbar et al., 1994) para traduzir características espaciais e de cor em um vetor numérico auditável, avaliado por três regras de decisão de complexidade crescente: escore linear ABCD calibrado, classificador de Distância Mínima por protótipos padronizados (Gonzalez & Woods, 2018, Cap. 12) e máquina de vetores de suporte linear (`cv::ml::SVM`).

### 2.2 Fontes e Condições de Uso de Materiais de Terceiros

| Recurso / Biblioteca / Base | Origem e Referência | Licença / Condições de Uso | Forma de Utilização no Projeto |
| :--- | :--- | :--- | :--- |
| **Melanoma Cancer Dataset** | Bhavesh Mittal (Kaggle, 2023) | Uso público para fins acadêmicos, educacionais e pesquisa científica (derivado de acervos públicos ISIC). | Não redistribuído em massa no Git; baixado localmente via `scripts/download_dataset.sh` e `.ps1`. Apenas $8$ amostras de benchmark são versionadas em `docs/benchmark/` para reprodução imediata. |
| **OpenCV (`core`, `imgproc`, `imgcodecs`, `photo`, `ml`)** | OpenCV Developer Team (4.x / 5.x) | Licença Apache 2.0. | Operações matriciais, filtros morfológicos, *inpainting* de Telea, espaços de cor, momentos, contornos, `grabCut` e `cv::ml::SVM`. |
| **Máscaras de Referência (`docs/ground_truth/`)** | Autoria própria da equipe (Grupo 09) | Produzidas no repositório sob o mesmo escopo acadêmico. | Delineamento poligonal suavizado por subdivisão de Chaikin para avaliação espacial (`IoU`/`Dice`). |
| **Ferramentas de Build e Linguagem** | C++20, CMake, Ninja, CTest | Padrão ISO C++ / BSD 3-Clause (CMake) / Apache 2.0 (Ninja). | Compilação multiplataforma e suíte de verificação automatizada. |

---

## 3. Conjunto de Dados, Referências e Protocolo de Avaliação

### 3.1 Origem, Higiene e Particionamento do Acervo Principal
* **Acervo Principal:** [*Melanoma Cancer Dataset* (Kaggle — Bhavesh Mittal, 2023)](https://www.kaggle.com/datasets/bhaveshmittal/melanoma-cancer-dataset/data), contendo **$13.879$ imagens RGB** em resolução padronizada de $224 \times 224$ pixels (`.jpg`), sem exclusões de amostras válidas na inspeção oficial:
  * **Partição `train/` ($11.879$ imagens):** `train/Benign` ($6.289$) e `train/Malignant` ($5.590$);
  * **Partição `test/` ($2.000$ imagens):** `test/Benign` ($1.000$) e `test/Malignant` ($1.000$).
* **Higiene de Versionamento:** Os arquivos compactados e as pastas brutas do dataset completo não são versionados no Git (`.gitignore`), sendo obtidos via `scripts/download_dataset.sh` (Linux/macOS) ou `scripts/download_dataset.ps1` (Windows).

### 3.2 Conjunto de Benchmark e Máscaras de Referência (`docs/ground_truth/`)
Como o dataset original fornece apenas rótulos em nível de imagem (`Benign` vs. `Malignant`) e não inclui máscaras pixel a pixel, foi construído um benchmark de **$8$ imagens representativas** (`docs/benchmark/`) pareadas com **$8$ máscaras binárias de referência** (`docs/ground_truth/<id>_gt.png`), versionadas no repositório para reprodução imediata sem necessidade de download externo:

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

* **Protocolo de Anotação e Caráter Exploratório do Experimento 1:** As máscaras $M_{\text{GT}}(x,y) \in \{0, 255\}$ foram delineadas pelos integrantes da equipe por contorno poligonal anatômico suavizado por subdivisão de curvas de Chaikin sobre a fronteira macroscópica de pigmentação, **sem utilizar saídas de Otsu ou GrabCut**, excluindo espículas de pelos, anéis de lente e reflexos externos. **Declaração de validade:** por se tratar de um conjunto reduzido ($N = 8$) em que cinco amostras (`6068`, `7280`, `benign_1`, `malignant_100` e `malignant_5603`) também orientaram a calibração de heurísticas do pipeline (proteção de núcleo, *clamping flat-field* e adaptação de limiar em `segmentOtsu`), **a avaliação de segmentação no Experimento 1 tem caráter estritamente exploratório/diagnóstico** sobre cenários típicos e de estresse — ela valida a coerência comparativa entre métodos nas mesmas referências, mas não comprova generalização populacional irrestrita de $\text{IoU}$/$\text{Dice}$.

### 3.3 Protocolo de Divisão em 3 Vias e Auditoria Anti-Vazamento (Experimento 2)
Para o reconhecimento de padrões em larga escala ($N = 4.000$ imagens, cobrindo **$100\%$ da partição oficial `test/`**), aplicamos separação estrita sem vazamento:
1. **Seleção determinística e divisão em 3 vias:** `DatasetManager::listImages` ordena os arquivos lexicograficamente por caminho/ID. Com `--samples 1000`, são coletadas as primeiras $1.000$ imagens de `train/Benign` e $1.000$ de `train/Malignant` ($2.000$ imagens de `train/`), subdivididas deterministicamente em **Treino ($75\%$, $N = 1.500$: $750$ por classe)** e **Validação ($25\%$, $N = 500$: $250$ por classe)**. A partição **Teste Cego** utiliza integralmente todas as **$2.000$ imagens de `test/`** ($1.000$ `Benign` + $1.000$ `Malignant`). *(Nota: como a subdivisão Treino/Validação segue a ordem lexicográfica dos IDs em `train/`, essa escolha é registrada como limitação metodológica na Seção 7.3.)*
2. **Isolamento em tempo de compilação (`BlindFeatureSample`):** As imagens de teste cego entram em `ImageProcessor::processPipeline` com ID `"blind_sample"` e rótulo fictício fixo; os métodos `predict*BatchBlind` recebem apenas os descritores numéricos dos pixels.
3. **Auditoria de disjunção e duplicatas (`verifyThreeWayDisjointness`):** Verifica sobreposição de caminhos canônicos e colisões de conteúdo de pixel por **Hash FNV-1a 64-bit** (`computeImageHash`). Resultado verificado: **`0` sobreposições de caminhos** e **`0` imagens duplicadas** entre Treino, Validação e Teste Cego.
4. **Controle negativo (*Anti-Peeking*):** Embaralhamento aleatório dos rótulos de treino com semente fixa `std::mt19937(42)` antes de treinar a SVM, garantindo que nenhum atalho espúrio vaze informação do teste.

---

## 4. Pipeline Final, Justificativa das Decisões e Auditoria ABCD

### 4.1 Papel das Etapas no Fluxo Integrado
A arquitetura em `melanoma::io::DatasetManager`, `melanoma::core::ImageProcessor` e `melanoma::core::LesionClassifier` organiza o fluxo completo em quatro macroetapas:

1. **Pré-processamento (`detectHairs`, `removeHairs`, `applyBilateralFilter`, `createFieldOfViewMask`, `prepareSegmentationChannel`):**
   * Remove fibras capilares via *DullRazor* em dois estágios (Black-Hat $7\times 7$ + colinearidade em $8$ direções de $9\text{ px}$ + proteção de núcleo sólido escuro `solidLesionCore` + filtragem topológica sem preenchimento de laços fechados + *Inpainting* de Telea raio $3$).
   * Aplica filtro bilateral ($d=5, \sigma=25$) exclusivamente no ramo de segmentação, preservando `inpainted` nítido para extração cromática.
   * Detecta o anel de vinheta conectado à moldura externa ($I_{\text{gray}} < 28$ ou $> 240$), combina com abertura elíptica de $92\%$, converte para o canal perceptual CIE $L^*a^*b^*$ realçado para melanina com penalidade verde/azul e aplica correção *flat-field* com *clamping* ($I_{\text{bg}} \le m_{\text{skin}} + 14$).
2. **Segmentação e Localização (`segmentOtsu`, `segmentGrabCut`, `applyMorphologyAndFilter`):**
   * Binarização de Otsu restrita aos pixels válidos do FoV (com regra adaptativa entre lesões pequenas e extensas) ou refinamento iterativo por cortes em grafos (`cv::grabCut`, $3$ iterações).
   * Pós-processamento com abertura elíptica ($5\times 5$), fechamento ($9\times 9$), seleção de componente conexo ponderada pela distância gaussiana ao centro (`keepLargestConnectedComponent`) e preenchimento de cavidades (`fillMaskHoles`).
3. **Representação e Descrição (`extractFeatures`, `extractColorFeatures`, `toFeatureVector`):**
   * Calcula descritores morfológicos (Assimetria A, Borda B, Diâmetro/Elipse D, Momentos de Hu) e cromáticos (Cor C estritamente dentro de `finalMask`), exportando $40$ colunas em `metrics.csv` e montando o vetor de $20$ atributos padronizado por *Z-score*.
4. **Inferência e Decisão (`LesionClassifier`):**
   * Executa a classificação experimental entre padrão `Benign` e `Malignant` por meio de três modelos comparáveis: **ABCD Calibrado** (regra ponderada com limiar $\tau^*$ calibrado na validação), **Distância Mínima** (protótipos médios *Z-score*) e **`cv::ml::SVM` Linear** (regularização $C$ selecionada na validação).

![Figura 1 — Etapas do Pipeline de PDI em Amostra Pilosa (7280.jpg)](./figures/fig1_pipeline_7280.png)
*Figura 1: Progressão visual das etapas do pipeline implementado na amostra desafiadora `7280.jpg`: (1) entrada original com pelos densos cruzados; (2) máscara de pelos detectada pelo DullRazor em dois estágios; (3) reconstrução dérmica por Inpainting de Telea; (4) máscara binária final após Otsu no canal CIE $L^*a^*b^*$ e morfologia; e (5) comparação entre contorno previsto (verde) e referência independente (ciano, $\text{IoU} = 0,810$, $\text{Dice} = 0,895$).*

### 4.2 Justificativa das Decisões Técnicas e Hiperparâmetros

| Componente | Valor / Decisão Implementada | Justificativa Técnica em PDI |
| :--- | :--- | :--- |
| **Black-Hat + Colinearidade** | Disco elíptico $7\times 7$ + $8$ kernels lineares ($L=9\text{ px}$), limiar $\min(\text{opt}, 8)$, área $\ge 12$, `maxSpan` $\ge 11$ | Elementos $7\times 7$ fecham apenas vales estreitos ($\le 5\text{ px}$), evitando capturar o núcleo compacto de lesões pequenas (`benign_1`); as $8$ orientações distinguem fibras alongadas de poros pontuais. |
| **Proteção de Núcleo + Topologia** | `solidLesionCore` ($7\times 7$ fecho+abertura) e `connectedComponentsWithStats` | Impede que centros muito escuros sejam tratados como pelos e evita o preenchimento indesejado de polígonos fechados formados por fios cruzados (`7280`). |
| **Inpainting e Bilateral** | `cv::INPAINT_TELEA` (raio $3$) + `bilateralFilter` ($d=5, \sigma_c=\sigma_s=25$) | Raio $3$ reconstrói fios finos sem borrar textura interna; o filtro bilateral suaviza ruído da pele sadia apenas antes da segmentação, mantendo a ROI fidedigna para métricas de cor. |
| **FoV e *Flat-Field* Clamped** | Extremos $<28$ ou $>240$ **conectados à moldura**, elipse $92\%$, `skinMedian + 14`, $\sigma=35$ | Impede que núcleos escuros centrais sejam confundidos com vinheta; a mediana no anel periférico e o *clamping* evitam auto-atenuação de lesões extensas (`benign_6299`, `malignant_100`). |
| **Limiar Adaptativo em `segmentOtsu`** | $\max(\text{Otsu}, \mu + 0,85\sigma)$, reduzido para $\min(\text{Otsu}, \mu + 0,55\sigma)$ se `activeFraction` $\ge 0,22$ | Contém halos róseos suaves em lesões pequenas (`benign_1`), mas evita subsegmentar apenas o sub-núcleo mais escuro em lesões extensas heterogêneas (`malignant_100`, `malignant_5603`). |
| **Pós-processamento Morfológico** | Abertura $5\times 5$, fechamento $9\times 9$, peso central $\sigma=0,28 W$, `fillMaskHoles` | A abertura rompe pontes finas residuais com a borda, o fechamento une sub-regiões internas da lesão e a ponderação central descarta artefatos periféricos (régua/tinta). |
| **Vetor de $20$ Atributos para Classificação** | $4$ subescores ABCD + `abcd_score` + $10$ morfológicos (`compactness`, `circularity`, `solidity`, `borderRadialVariance`, `equivDiameter`, eixos, assimetrias) + $5$ cromáticos (`colorClusters`, $\mu_{L^*}, \sigma_{L^*}, \mu_{a^*}, \sigma_{a^*}$) | Mantém dimensionalidade compacta e diretamente interpretável pela regra ABCD. `huMoments` (alta variância numérica em contornos discretos), `area`/`perimeter`/`aspectRatio` (já capturados pelos eixos e diâmetro equivalente) e `BGR`/`HSV`/`b*` (redundantes com `L*`, `a*` e `color_clusters`) ficaram no `metrics.csv` para auditoria sem inflar a SVM Linear. |
| **Modelos e Grade de Hiperparâmetros** | Calibração de $\tau \in [2,50; 7,00]$ (passo $0,05$) e SVM Linear $C \in \{0,005; 0,01; 0,02; 0,05; 0,1; 0,25; 0,5\}$ | Modelos de fronteira linear/protótipo reduzem o risco de sobreajuste frente a SVMs RBF ou árvores profundas quando há apenas $1.500$ exemplos de treino e características macroscópicas simples; a seleção ocorre estritamente na validação. |

### 4.3 Auditoria de Domínio Matemático, Unidades e Definições no `metrics.csv` ($40$ Colunas)
A tabela abaixo documenta todas as **$40$ colunas** exportadas em `metrics.csv` (`src/main.cpp`, `src/core/ImageProcessor.cpp` e `tests/test_dataset_io.cpp`):

| Grupo | Colunas no `metrics.csv` | Definição Matemática / Algoritmo | Unidade | Domínio Estrito | Garantia Implementada no Código |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **Meta** | `image_id`, `split`, `label` | Identificador da amostra, partição (`Train`/`Test`) e rótulo de origem | texto | categórico | Extraído via `DatasetManager` ou inferido do nome de arquivo |
| **D** | `area_px` | Área do contorno principal da lesão $A = \text{contourArea}(C)$ | $\text{px}^2$ | $(0, 50176]$ | Validado $A > 0$ (`feat.valid`) |
| **D** | `perimeter_px` | Comprimento do arco fechado $P = \text{arcLength}(C)$ | $\text{px}$ | $(0, \infty)$ | Calculado sobre o contorno externo fechado |
| **D** | `equiv_diameter_px` | Diâmetro de círculo de mesma área $D_{\text{eq}} = \sqrt{\frac{4A}{\pi}}$ | $\text{px}$ | $(0, 252,3]$ | Estritamente consistente com `area_px` |
| **D** | `major_axis_px`, `minor_axis_px` | Eixos maior e menor da elipse ajustada (`cv::fitEllipse`) | $\text{px}$ | $D_{\text{maj}} \ge D_{\text{min}} > 0$ | Ordenados via `std::max` e `std::min` |
| **D** | `aspect_ratio` | Razão de aspecto da caixa delimitadora $W_{\text{bbox}} / H_{\text{bbox}}$ | adim. | $(0, \infty)$ | Divisão protegida contra $H_{\text{bbox}} = 0$ |
| **D** | `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h` | Coordenadas e dimensões da *bounding box* do contorno principal | $\text{px}$ | inteiros $\ge 0$ | `cv::boundingRect(mainContour)` |
| **B** | `compactness` | Índice de Polsby-Popper $C = \frac{P^2}{4\pi A}$ | adim. | $[1,0;\; \infty)$ | `std::max(1.0, (P*P)/(4*pi*A))` |
| **B** | `circularity` | Fator de forma isoperimétrico $\text{Circ} = \frac{4\pi A}{P^2} = \frac{1}{C}$ | adim. | $(0,0;\; 1,0]$ | `std::clamp(1.0 / compactness, 0.0, 1.0)` |
| **B** | `solidity` | Razão de convexidade $S = \frac{A}{A_{\text{convexHull}}}$ | adim. | $(0,0;\; 1,0]$ | `std::clamp(area / max(area, hullArea), 0.0, 1.0)` |
| **B** | `border_radial_var` | Variância radial normalizada $\frac{1}{N \mu_r^2}\sum_{k=1}^N (r_k - \mu_r)^2$ | adim. | $[0,0;\; \infty)$ | Soma de quadrados dividida por $\mu_r^2 > 0$ |
| **A** | `asymmetry_major`, `asymmetry_minor` | Razão de área não sobreposta ($\text{XOR}$) ao rebater a máscara centrada no centroide sobre os eixos de inércia maior e menor: $\frac{\|M \oplus \text{flip}(M)\|_1}{2\|M\|_1}$ | adim. | $[0,0;\; 1,0]$ | Translação exata do centroide para $(111,5; 111,5)$ + `std::min(1.0, ...)` |
| **A** | `asymmetry_index` | Média biaxial $A_{\text{idx}} = \frac{1}{2}(A_{\text{maj}} + A_{\text{min}})$ | adim. | $[0,0;\; 1,0]$ | Média aritmética simples de dois valores em $[0, 1]$ |
| **A** | `hu1`, `hu2` | $1^\circ$ e $2^\circ$ Momentos Invariantes de Hu em escala logarítmica $-\operatorname{sgn}(h_i)\log_{10}|h_i|$ | $\log_{10}$ | $(-\infty, +\infty)$ | Proteção contra *underflow* ($|h_i| > 10^{-30}$) |
| **C** | `color_clusters` | Quantidade de grupos cromáticos ABCD com cobertura $\ge 3\%$ da área da máscara `finalMask` | grupos | $\{1, 2, 3, 4, 5, 6\}$ | `std::clamp(..., 1, 6)` restrito a `maskPtr[x] > 0` |
| **C** | `lesion_mean_l`, `lesion_std_l`, `lesion_mean_a`, `lesion_std_a`, `lesion_mean_bstar`, `lesion_std_bstar`, `lesion_mean_b`, `lesion_mean_g`, `lesion_mean_r` | Média e desvio-padrão nos canais $L^*, a^*, b^*$ e média nos canais $B, G, R$ estritamente dentro de `finalMask` | níveis ($8\text{ bits}$) | $[0,0;\; 255,0]$ | `cv::meanStdDev(img, mean, std, binaryMask)` |
| **Decisão** | `abcd_score`, `predicted_pattern` | Índice linear $1,3A + 0,1B + 0,5C + 0,5D$ e classe predita (`Benign`/`Malignant`) | pts / texto | $[1,00;\; 8,90]$ | Modelo carregado (`--load-model`) ou limiar padrão $4,75$ |
| **GT** | `gt_iou`, `gt_dice`, `gt_precision`, `gt_recall`, `gt_area_error` | Métricas de sobreposição espacial contra `docs/ground_truth/<id>_gt.png` | adim. | $[0,0;\; 1,0]$ (e $[0, \infty)$ p/ erro de área) | `ImageProcessor::compareMasks` (`-1.0` quando sem GT) |
| **Status** | `success` | Indicador binário de êxito da segmentação | booleano | `{0, 1}` | `1` quando contorno válido foi isolado |

*(Nota: o módulo `extractColorFeatures` também calcula internamente médias e desvios-padrão no espaço `HSV` na estrutura `ColorFeatures`, utilizados na detecção dos `color_clusters`, sem exportação adicional dessas colunas ao `metrics.csv`.)*

### 4.4 Demonstração de Correspondência entre Regiões Segmentadas e Medidas no CSV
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

## 5. Experimento Controlado 1 (Baseline, Fatorial $2 \times 2$ e Ablação na Segmentação)

### 5.1 Protocolo, Baseline Explícito e Pergunta Experimental
* **Baseline de Referência:**
  1. **Baseline de Canal e Iluminação (Ablação):** Otsu em escala de cinza invertida sem supressão de vinhetamento (`--channel gray --no-vignette-filter`);
  2. **Baseline de Pré-processamento Capilar (Fatorial $2\times 2$):** Execução sem remoção de pelos (`--no-inpaint`) para cada segmentador (`otsu` e `grabcut`).
* **Pergunta Experimental:** Avaliando contra as **mesmas máscaras de referência (`docs/ground_truth/<id>_gt.png`)**, qual é o efeito isolado da remoção morfológica de pelos (*DullRazor* em dois estágios + Inpainting de Telea) sobre **Otsu** e **GrabCut**, e qual a contribuição do canal perceptual CIE $L^*a^*b^*$ com filtro de vinheta frente ao baseline em escala de cinza?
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

  # 5. Baseline / Ablação: Otsu em Escala de Cinza Sem Supressão de Vinheta (--channel gray --no-vignette-filter)
  ./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --channel gray --no-vignette-filter --output-dir images/results/exp_gray_no_vignette
  ```

### 5.2 Tabela Consolidada de Indicadores Quantitativos ($\text{IoU}$ / Jaccard e $\text{Dice}$ contra `docs/ground_truth/`)

| Amostra (`ID`) | Rótulo | **Otsu + Sem Pelos** (`--no-inpaint`)<br/>$\text{IoU}$ / $\text{Dice}$ | **Otsu + Com Remoção de Pelos**<br/>$\text{IoU}$ / $\text{Dice}$ | **GrabCut + Sem Pelos** (`--no-inpaint`)<br/>$\text{IoU}$ / $\text{Dice}$ | **GrabCut + Com Remoção de Pelos**<br/>$\text{IoU}$ / $\text{Dice}$ | **Baseline/Ablação: Gray Sem Vinheta**<br/>$\text{IoU}$ / $\text{Dice}$ |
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

### 5.3 Análise Técnica Aprofundada: Otsu × GrabCut e Impacto da Remoção de Pelos

![Figura 2 — Experimento Controlado: Impacto da Remoção de Pelos contra Verdade-Terreno (7280.jpg)](./figures/fig2_hair_impact_7280.png)
*Figura 2: Comparação controlada na amostra pilosa `7280.jpg` contra a mesma máscara de referência independente (`docs/ground_truth/7280_gt.png`, contorno ciano). Sem a remoção de pelos, o algoritmo GrabCut vaza ao longo das fibras capilares ($\text{IoU} = 0,615$, erro de área de $61,4\%$); com o DullRazor ativado, o GrabCut sobe para $\text{IoU} = 0,767$ ($+15,2\%$) e o Otsu atinge $\text{IoU} = 0,810$ com erro de área de apenas $3,5\%$.*

1. **Por que a remoção de pelos é decisiva para o GrabCut e para a extração cromática em lesões pilosas (`7280.jpg`)?**
   * **No método GrabCut:** Sem a remoção de pelos (`GrabCut + --no-inpaint`), os fios pretos que se estendem da lesão central até as bordas da imagem são modelados pelas misturas gaussianas (GMM) como parte da cor de primeiro plano (*foreground*). Como consequência, o corte em grafo (`cv::grabCut`) vaza ao longo das ramificações capilares, inflando a área segmentada para $14.303\text{ px}$ (erro de área de **$61,4\%$**) e derrubando o **$\text{IoU}$ para $0,615$ ($\text{Dice} = 0,761$)**. Quando ativamos a remoção morfológica de pelos (`GrabCut + Inpaint`), as pontes capilares são eliminadas antes da otimização do grafo, elevando o **$\text{IoU}$ para $0,767$ (+15,2 pontos percentuais)** e o **$\text{Dice}$ para $0,868$ (+10,7 pontos percentuais)**.
   * **No método de Otsu + Morfologia:** O pós-processamento morfológico de abertura ($5 \times 5$) após Otsu já consegue romper fios finos periféricos mesmo sem inpainting ($\text{IoU} = 0,825$ sem inpaint vs. $0,810$ com inpaint, onde a remoção de pelos reduz o erro relativo de área de $9,9\%$ para **$3,5\%$** — $9.105\text{ px}$ previstos contra $9.034\text{ px}$ da referência). Contudo, **na extração de descritores cromáticos (C)** de `7280.jpg`, deixar de remover os pelos contamina severamente a região interna da máscara com pixels pretos dos cabelos: a luminância média medida cai de $L^* = 160,47$ para $147,42$ ($-13,05$ níveis) e o desvio interno salta de $\sigma_{L^*} = 17,20$ para $22,59$ ($+31,3\%$).
2. **Validação em Lesões Pequenas de Núcleo Escuro com Fio Isolado (`benign_1.jpg`):**
   * Na amostra `benign_1.jpg` ($A_{\text{GT}} = 1.101\text{ px}$), o detector em dois estágios ($7 \times 7$ Black-Hat + colinearidade em $8$ orientações + máscara `solidLesionCore`) removeu $100\%$ do fio capilar à esquerda mantendo **exatamente o mesmo $\text{IoU} = 0,795$ e $\text{Dice} = 0,886$** (e a mesma área $A = 1.312\text{ px}$, com $\text{Recall} = 99,8\%$) antes e depois do inpainting, preservando integralmente o núcleo escuro da lesão.
3. **Comparação Direta Otsu vs. GrabCut:**
   * Em nevos bem circunscritos (`benign_100`, `benign_6300`, `benign_6299`) e em lesões heterogêneas com bordas contínuas (`malignant_100`), o refinamento por **GrabCut** supera a limiarização de Otsu, alcançando **$\text{IoU} = 0,934$ ($\text{Dice} = 0,966$)** em `benign_100` e **$\text{IoU} = 0,885$ ($\text{Dice} = 0,939$)** em `malignant_100`.
   * Em contrapartida, em imagens com halo eritematoso difuso (`7280.jpg`), o modelo GMM do GrabCut tende a absorver o halo rosado perilesional ($A = 11.581\text{ px}$, $\text{IoU} = 0,767$) e suavizar excessivamente o contorno ($C = 1,364$), enquanto a limiarização de **Otsu no canal CIE $L^*a^*b^*$** preserva melhor a fronteira melanocítica real ($\text{IoU} = 0,810$, $\text{Dice} = 0,895$, erro de área de apenas $3,5\%$).
4. **Impacto da Supressão de Vinheta e do Canal CIE $L^*a^*b^*$ (Ablação contra Baseline):**
   * Ao retornar ao baseline em escala de cinza sem filtro FoV/flat-field (`--channel gray --no-vignette-filter`), a média global cai de $\text{IoU} = 0,8705$ ($\text{Dice} = 0,9299$) para $\text{IoU} = 0,8518$ ($\text{Dice} = 0,9192$). Em particular, na amostra `malignant_5603.jpg` (que possui um lóbulo inferior avermelhado/alaranjado), a escala de cinza perde parte da região eritematosa ($\text{Recall}$ cai de $99,2\%$ para $91,3\%$ e o $\text{IoU}$ cai de $0,939$ para $0,884$), demonstrando a importância de combinar os canais cromáticos $a^*$ e $b^*$ à luminância invertida $255 - L^*$.

---

## 6. Experimento Controlado 2: 4 Iterações Intercaladas em 3 Vias na Classificação ($N = 4.000$)

Para avaliar se **os tratamentos de PDI (*DullRazor* em dois estágios + Inpainting de Telea, Filtro Bilateral, Supressão de Vinheta FoV + *Flat-Field* e canal CIE $L^*a^*b^*$)** melhoram o poder discriminatório dos descritores na separação entre `Malignant` e `Benign` frente ao **baseline bruto (`SEM_PDI`)**, executamos um **experimento fatorial em $4$ iterações intercalando treino+validação (`train/`) e teste cego (`test/`) com e sem tratamentos de PDI**, comparando **três modelos de decisão**:
1. **Classificador ABCD Calibrado na Validação** (baseline interpretável com limiar $\tau^*$ otimizado na partição de validação);
2. **Classificador de Distância Mínima** (vetores protótipos médios padronizados via *Z-score*, conforme Gonzalez & Woods, Cap. 12);
3. **Classificador Supervisionado `cv::ml::SVM` Linear** (parâmetro de regularização $C$ selecionado estritamente na partição de validação).

### 6.1 Auditoria Anti-Vazamento e Comandos Reprodutíveis
* **Divisão em 3 Vias:** Treino ($1.500$ imagens de `train/`), Validação ($500$ imagens de `train/`) e Teste Cego ($2.000$ imagens = $100\%$ de `test/`).
* **Integridade Verificada:** `0` sobreposições de caminhos (`Treino ∩ Validação ∩ Teste`), `0` duplicatas de pixels via Hash FNV-1a 64-bit e isolamento `BlindFeatureSample` na inferência.
* **Controle Negativo (*Anti-Peeking*):** Treinando a SVM sobre os mesmos vetores de atributos com os rótulos de treino embaralhados aleatoriamente (`std::mt19937(42)`), o desempenho nos $2.000$ testes cegos caiu para **$1.042 / 2.000$ acertos ($52,1\%$)** — próximo ao acaso ($50,0\%$), confirmando a inexistência de vazamento de rótulo.

```bash
# 1. Compila em modo Release (-O3) e executa as 4 iteracoes sobre 1500 Treino + 500 Validacao + 2000 Teste Cego
cmake -S . -B build/unix-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/unix-release
./build/unix-release/melanoma_pdi --dataset images/input --samples 1000 --evaluate-classifier --save-model images/results/full_scale/melanoma_model.yml --output-dir images/results/full_scale

# 2. Carrega o modelo salvo para predizer novas imagens avulsas (ex.: benchmark de 8 imagens)
./build/unix-release/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --load-model images/results/full_scale/melanoma_model.yml --output-dir images/results/exp_loaded_pred
```

### 6.2 Tabela Consolidada das 4 Iterações Intercaladas ($N_{\text{treino}} = 1.500$, $N_{\text{val}} = 500$, $N_{\text{teste cego}} = 2.000$)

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

### 6.3 Interpretação Técnica dos Resultados nos $2.000$ Testes Cegos

1. **Evidência Experimental Consistente do Ganho dos Tratamentos de PDI (Iteração 4 [`COM_PDI → COM_PDI`] vs. Iteração 1 [`SEM_PDI → SEM_PDI`]):**
   * **Classificador ABCD Calibrado:** **`+342` detecções corretas adicionais** ($1.029/2.000 \to 1.371/2.000$, **$+17,1$ p.p.** em acurácia e **$+0,100$** em F1), com *gap* de generalização treino–teste de $+3,0$ p.p. (`71,5%` vs. `68,5%`).
   * **Classificador de Distância Mínima (Gonzalez & Woods):** **`+330` detecções corretas adicionais** ($1.004/2.000 \to 1.334/2.000$, **$+16,5$ p.p.** em acurácia e **$+0,093$** em F1), com *gap* de $+8,1$ p.p.
   * **SVM Linear (`cv::ml::SVM`, $C=0,005$ selecionado na validação):** **`+242` detecções corretas adicionais** ($1.145/2.000 \to 1.387/2.000$, **$+12,1$ p.p.** em acurácia e **$+0,076$** em F1), atingindo **$82,2\%$ de Sensibilidade** ($822/1.000$ padrões `Malignant`) com *gap* controlado de $+10,9$ p.p.
2. **Por que o Pipeline Sem PDI (`SEM_PDI`) Colapsa Próximo ao Acaso ($50,2\%\text{--}57,2\%$)?**
   * Sem *DullRazor*, sem máscara FoV e sem canal CIE $L^*a^*b^*$ com correção *flat-field*, artefatos periféricos (vinhetamento de lente e pelos escuros) corrompem a binarização de Otsu nas imagens benignas do conjunto `test/`, derrubando a especificidade para **$34,5\%\text{--}40,5\%$** (mais de $595$ falsos positivos em $1.000$ amostras benignas). Ao aplicar PDI na etapa de teste (`COM_PDI`), a especificidade sobe imediatamente para **$70,7\%\text{--}74,4\%$** nos modelos ABCD/Distância Mínima.
3. **Análise Crítica — Por que a SVM Linear da Iteração 2 (`SEM_PDI → COM_PDI`: $71,7\%$, $\text{F1} = 0,736$) superou a da Iteração 4 ($69,3\%$, $\text{F1} = 0,728$)?**
   * Observando as $4$ iterações, o fator determinante para todos os três modelos é a qualidade da extração **na fase de teste** (`COM_PDI` no teste eleva todos os classificadores em $+12$ a $+17$ p.p., enquanto aplicar `SEM_PDI` no teste derruba até modelos treinados em dados limpos — Iteração 3: $50,7\%\text{--}57,1\%$).
   * Na SVM Linear, treinar sobre os descritores mais ruidosos do modo `SEM_PDI` produziu um hiperplano mais conservador para a classe positiva (`644/1.000` acertos em `Benign` vs. `565/1.000` na Iteração 4, reduzindo os falsos positivos em $79$ imagens), ao custo de leve queda de sensibilidade (`78,9%` vs. `82,2%`). Além disso, a Iteração 4 sofreu leve deslocamento de distribuição entre os $2.000$ primeiros exemplos de `train/` (`Val = 80,6%`) e o conjunto oficial `test/` (`69,3%`), evidenciando o impacto da amostragem lexicográfica sem embaralhamento (Seção 7.3).
4. **Persistência e Inferência em Novas Imagens (`--save-model` $\to$ `--load-model`):**
   * O modelo treinado da Iteração 4 pode ser persistido em disco (`melanoma_model.yml` + `melanoma_model_svm.yml`) e recarregado via `--load-model` para predizer novas imagens sem retreinamento.

---

## 7. Análise de Sucessos, Falhas, Limitações e Ameaças à Validade

### 7.1 Exemplos Documentados de Acerto

![Figura 3 — Supressão de Vinheta (6068) e Proteção de Núcleo Escuro (benign_1)](./figures/fig3_vignette_and_small_core.png)
*Figura 3: Casos de sucesso em cenários de estresse — à esquerda (`6068.jpg`), supressão completa dos cantos brancos, anel de lente, régua milimétrica e tinta cirúrgica verde ($\text{IoU} = 0,820$, $\text{Precisão} = 100\%$); à direita (`benign_1.jpg`), detecção exclusiva do fio capilar lateral com $0\text{ px}$ removidos do núcleo escuro da lesão ($\text{IoU} = 0,795$, $\text{Dice} = 0,886$).*

![Figura 4 — Segmentação em Lesões Extensas e Policromáticas](./figures/fig4_polychromatic_benchmark.png)
*Figura 4: Concordância de fronteira entre contorno previsto (verde) e referência independente (ciano) em lesões extensas e policromáticas (`benign_6299`: $\text{IoU} = 0,940$; `malignant_100`: $\text{IoU} = 0,860$, `abcd_score = 6.22`; `malignant_5603`: $\text{IoU} = 0,939$, `abcd_score = 5.92`), validadas graças ao FoV restrito à moldura externa e à correção flat-field com clamping.*

1. **Isolamento Preciso sob Vinhetamento Severo e Tinta Cirúrgica (`6068.jpg`):** O pipeline descartou $100\%$ dos cantos brancos saturados, do anel de sombra da lente, dos traços da régua e da marcação verde inferior, segmentando o nevo central com **$\text{Precisão} = 100,0\%$**, **$\text{IoU} = 0,820$** e **$\text{Dice} = 0,901$** (`abcd_score = 2.926`, `Benign`).
2. **Segmentação de Lesões Policromáticas Complexas (`malignant_100.jpg` e `malignant_5603.jpg`):** A mediana periférica do FoV combinada ao *clamping* *flat-field* evitou a subsegmentação de sub-regiões internas escuras, atingindo **$\text{IoU} = 0,860$ ($\text{Dice} = 0,925$)** em `malignant_100` e **$\text{IoU} = 0,939$ ($\text{Dice} = 0,968$)** em `malignant_5603` (`abcd_score = 6.217` e `5.918`).

### 7.2 Exemplos Documentados de Falha Parcial e Análise de Erros de Classificação
1. **Ondulação de Perímetro Pós-Inpainting em Redes Capilares Densas (`7280.jpg`):**
   * Embora a área segmentada por Otsu + DullRazor ($9.105\text{ px}$) coincida quase exatamente com a referência ($9.034\text{ px}$, erro de área de $3,5\%$, $\text{IoU} = 0,810$, $\text{Dice} = 0,895$), os múltiplos cruzamentos de pelos sobre a transição difusa da borda deixam pequenas reentrâncias após Telea, elevando o perímetro ($563,4\text{ px}$) e a compacidade ($C = 2,774$). Além disso, pela tonalidade castanho-clara homogênea (`color_clusters = 1`), o escore linear simples resulta em `4.394` ($< 4,75$), configurando um **falso negativo do classificador ABCD padrão** nessa amostra.
2. **Sensibilidade ao Halo Eritematoso em Lesões Muito Pequenas (`benign_1.jpg`):**
   * Em `benign_1.jpg`, o núcleo hiperpigmentado ($1.101\text{ px}$) é cercado por um halo róseo suave. O limiar inclui $1\text{ a }2\text{ px}$ desse halo ($A_{\text{pred}} = 1.312\text{ px}$, $\text{Recall} = 99,8\%$, $\text{Precisão} = 79,6\%$, $\text{IoU} = 0,795$, $\text{Dice} = 0,886$).
3. **Taxa de Falsos Positivos em `Benign` na Classificação Cega (Iteração 4):**
   * Na partição cega de $2.000$ imagens, o modelo **SVM Linear** obteve alta sensibilidade em `Malignant` ($82,2\%$, apenas $178$ falsos negativos), mas gerou **$435 / 1.000$ falsos positivos em `Benign`** (especificidade de $56,5\%$), enquanto o **ABCD Calibrado** apresentou $293$ FP ($70,7\%$) e $336$ FN ($66,4\%$), e a **Distância Mínima** apresentou $256$ FP ($74,4\%$) e $410$ FN ($59,0\%$). Esse comportamento decorre de dois fatores: (i) nevos benignos extensos ou alongados próximos à borda (como `benign_6299`) compartilham faixas de área, diâmetro e compacidade com melanomas; e (ii) os $20$ atributos atuais não capturam microestruturas de textura interna (como glóbulos, rede pigmentar atípica ou véu azul-esbranquiçado).

### 7.3 Limitações Técnicas e Ameaças à Validade
* **Validade interna do benchmark de segmentação ($N = 8$):** As máscaras `docs/ground_truth/` foram anotadas pelos autores sem revisão por dermatologista e cinco dessas amostras orientaram ajustes de parâmetros no pipeline; portanto, o Experimento 1 tem alcance **exploratório** e não comprova generalização populacional de segmentação.
* **Amostragem lexicográfica no split Treino/Validação:** `DatasetManager::listImages` seleciona arquivos por ordem lexicográfica de nome antes da separação 75%/25% em `train/`, o que explica a diferença observada entre a validação da Iteração 4 (`80,6%` na SVM) e o teste cego oficial (`69,3%`).
* **Resolução padronizada e condições extremas:** O redimensionamento prévio do dataset para $224 \times 224$ px suaviza microdetalhes de borda; lesões amelanóticas (baixo contraste com a pele), iluminação muito desigual, reflexos extensos de gel ou cobertura pilosa severa continuam sendo fontes relevantes de erro.
* **Escopo excluído:** Redes neurais profundas (CNNs / U-Net), descritores dermatoscópicos microestruturais (Gabor/Wavelets/GLCM) e qualquer aplicação ou validação clínica real.

---

## 8. Atendimento aos Objetivos, Conclusão e Melhorias Futuras

### 8.1 Confronto entre Objetivos e Entregas
| Objetivo Definido (M1 → M3) | Status | Evidência Verificável |
| :--- | :---: | :--- |
| Remover pelos e suprimir vinhetamento preservando núcleos escuros e cromaticidade interna | **Atendido** | `detectHairs`, `removeHairs`, `createFieldOfViewMask` e `prepareSegmentationChannel`; proteção comprovada em `benign_1` ($\text{IoU} = 0,795$ com $0\%$ de perda de núcleo) e melhora de $+15,2$ p.p. de IoU no GrabCut em `7280`. |
| Segmentar a lesão com comparação controlada contra referências independentes | **Atendido (exploratório)** | Benchmark `docs/benchmark/` vs `docs/ground_truth/` ($N=8$, $\text{Mean IoU} = 0,8705$, $\text{Mean Dice} = 0,9299$ com Otsu + DullRazor) e fatorial $2\times 2$ + ablação. |
| Extrair descritores ABCD auditados matematicamente dentro da ROI | **Atendido** | $40$ colunas em `metrics.csv`, domínios validados em `core_pipeline_test` e correspondência demonstrada na Seção 4.4. |
| Avaliar separação experimental de padrões em partições disjuntas sem vazamento | **Atendido** | Experimento 2 ($4.000$ imagens, $100\%$ de `test/`), auditoria FNV-1a (`0` duplicatas), controle negativo (`52,1%`) e persistência `.yml`. |
| Garantir reprodutibilidade, testes automatizados e documentação técnica completa | **Atendido** | CMake/Ninja, `scripts/download_dataset.*`, $4$ alvos no CTest (incluindo `failure_modes_test`), `README.md` e `docs/relatorio_m3.md`. |

### 8.2 Conclusão
O projeto entregou um pipeline completo, executável e determinístico em C++20 e OpenCV para segmentação, caracterização ABCD e classificação experimental de imagens dermatoscópicas, cumprindo o escopo estritamente acadêmico consolidado na etapa M3. Os resultados mostram que a combinação de remoção morfológica de pelos em dois estágios, restrição de Campo de Visão com *flat-field clamped* e canal CIE $L^*a^*b^*$ reduz artefatos severos de borda e eleva de forma consistente o desempenho de classificadores lineares e por protótipos no conjunto cego de $2.000$ imagens (`+12,1` a `+17,1` pontos percentuais frente ao baseline sem PDI). Ao mesmo tempo, a análise crítica evidencia limites claros — especificidade ainda moderada na SVM (`56,5%`), sensibilidade a halos e redes capilares densas, e caráter exploratório do conjunto $N=8$ de verdade-terreno —, mantendo todas as conclusões estritamente restritas às evidências medidas.

### 8.3 Melhorias Futuras
1. Validar o segmentador em bases externas com máscaras anotadas por especialistas (ex.: desafios ISIC) para eliminar o viés exploratório do conjunto reduzido;
2. Substituir a seleção lexicográfica por amostragem aleatória estratificada com validação cruzada *k-fold* sobre todas as $11.879$ imagens de `train/`;
3. Incorporar descritores de textura internos à ROI (GLCM, *Local Binary Patterns* ou filtros de Gabor) e reavaliar modelos não lineares (`SVM RBF`, `Random Forest`) com ajuste de ponto de operação via curvas ROC e Precision–Recall.

---

## 9. Instruções de Compilação, Reprodução, Ambiente e Testes Automatizados

### 9.1 Requisitos e Dependências
* **Compilador C++:** Compatível com C++20 (`GCC >= 11`, `Clang >= 14` ou `MinGW-w64 / GCC 15`);
* **CMake:** Versão $\ge 3.20$ e gerador `Ninja` ou `Make`;
* **OpenCV:** Versão $4.\text{x}$ ou $5.\text{x}$ (módulos `core`, `imgproc`, `imgcodecs`, `photo`, `ml`).

### 9.2 Ambiente de Verificação e Tempo de Execução Observado
* **Hardware e SO verificados nesta entrega:** Windows 11 x86\_64 (`Microsoft Windows NT 10.0.26300.0`), CPU Intel x86\_64 ($8$ núcleos lógicos), compilador MinGW-w64 GCC `15.2.0`, OpenCV `4.5.5`, execução em CPU sem GPU.
* **Tempo de execução medido:**
  * Suíte completa de testes (`ctest`, $4$ alvos em modo Debug): **`1,16 s`**;
  * Benchmark completo de $8$ imagens (`docs/benchmark` contra `docs/ground_truth`, gerando $56$ imagens PNG + `metrics.csv` em modo Debug): **`1,062 s`** ($\sim 133\text{ ms}$ por imagem incluindo I/O em disco).
* **Sementes aleatórias e determinismo:** O pipeline de PDI (`ImageProcessor`) e a seleção do dataset (`DatasetManager`) são **100% determinísticos** (sem aleatoriedade). A única fonte pseudoaleatória ocorre no controle negativo de permutação de rótulos em `src/main.cpp`, fixada com **`std::mt19937(42)`**.

### 9.3 Comandos de Compilação, Testes e Execução Mínima

#### Linux / macOS
```bash
# 1. Configurar e compilar o projeto
cmake -S . -B build/unix-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build/unix-debug

# 2. Executar a suíte de testes automatizados (4 testes CTest)
ctest --test-dir build/unix-debug --output-on-failure -V

# 3. Exemplo mínimo reproduzível (8 imagens de benchmark vs docs/ground_truth/)
./build/unix-debug/melanoma_pdi --input-dir docs/benchmark --gt-dir docs/ground_truth --output-dir images/results
```

#### Windows (PowerShell + MinGW/Ninja)
> **Nota:** O `CMakeLists.txt` copia automaticamente as DLLs do OpenCV para a pasta do executável; caso execute fora da IDE CLion, mantenha o diretório `bin` do compilador MinGW (ex.: `libstdc++-6.dll`, `libgcc_s_seh-1.dll`, `libwinpthread-1.dll`) e do OpenCV no `PATH`.
```powershell
cmake -S . -B build/win-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build/win-debug
ctest --test-dir build/win-debug --output-on-failure -V
.\build\win-debug\melanoma_pdi.exe --input-dir docs\benchmark --gt-dir docs\ground_truth --output-dir images\results
```

### 9.4 Cobertura da Suíte de Testes Automatizados (`CTest` — $4$ Alvos)
1. **`core_pipeline_test` (`--test-pipeline`):** Valida detecção de pelos, segmentação em elipse sintética deslocada ($\text{IoU} = 0,9976$, $\text{Dice} = 0,9988$), domínios matemáticos de todos os descritores ABCD, treinamento/inferência cega (`BlindFeatureSample`), persistência `.yml` e hash FNV-1a;
2. **`failure_modes_test` (`--test-failures`):** Valida tratamento seguro de situações de falha (imagem vazia, imagem uniforme sem lesão, `compareMasks` com matrizes vazias/incompatíveis/GT zerado, `loadModel` com arquivo inexistente, `trainSvm` com amostras insuficientes e `inspectDataset` em diretório inexistente);
3. **`dataset_integrity` (`--test-dataset`):** Verifica a contagem exata das $13.879$ imagens quando o dataset completo está baixado em `images/input`;
4. **`pipeline_smoke_test` (`--test-processing`):** Valida leitura de matrizes e estatísticas básicas em lote quando o dataset completo está presente.

---

## 10. Contribuições Individuais da Equipe e Evidências

| Integrante | Contribuições Principais (Implementação, Experimentos, Documentação e Revisão) | Evidências Verificáveis no Repositório |
| :--- | :--- | :--- |
| **Henrik Gomes Baltazar** | Arquitetura modular C++20/OpenCV (`DatasetManager`, `ImageProcessor`, `LesionClassifier`), refinamento do *DullRazor* em dois estágios com proteção de núcleo, supressão de vinheta FoV + *flat-field clamped*, avaliação contra verdade-terreno (`--gt-dir`, `compareMasks`, overlay duplo), implementação dos 3 classificadores em 3 vias com auditoria FNV-1a e persistência `.yml`, scripts de download e suíte CTest. | `src/io/DatasetManager.*`, `src/core/ImageProcessor.*`, `src/core/LesionClassifier.*`, `src/main.cpp`, `tests/test_dataset_io.cpp`, `scripts/download_dataset.*` e histórico Git (`fb8d1dc`, `ebf5691`, `47ca3a6`, `bb3a888`). |
| **Gustavo Pedrini** | Fundamentação bibliográfica da regra ABCD e do método *DullRazor*, construção e verificação anatômica das $8$ máscaras de referência (`docs/ground_truth/`), auditoria matemática dos domínios e unidades do `metrics.csv`, execução e análise estatística do experimento fatorial $2 \times 2$ na segmentação, resposta à devolutiva M1 e redação técnica dos relatórios. | `docs/ground_truth/*_gt.png`, `docs/revisao_m1_plano_m2.md`, `docs/relatorio_m2.md`, `docs/relatorio_m3.md`, `README.md` e commit `660e9e9`. |
| **Gabriel Victor Garcia Teixeira** | Estruturação inicial do repositório, `CMakeLists.txt`, `.gitignore` e proposta técnica M1; implementação inicial de remoção de pelos/segmentação; padronização do escopo não clínico; validação multiplataforma de compilação e execução (Windows/MinGW e Linux); preparação dos vídeos e demonstrações. | `CMakeLists.txt`, `.gitignore`, `docs/PROPOSTA.md`, `README.md`, histórico Git (`df87414`..`4a5e53f`, `8d50e13`) e links de apresentação M1/M2. |

---

## 11. Declaração de Uso de Inteligência Artificial Generativa

* **Ferramenta utilizada:** Google Gemini (assistente de codificação e documentação em sessão local/IDE).
* **Finalidade:** Apoio na refatoração modular em C++20/OpenCV (incluindo `LesionClassifier`, `cv::ml::SVM` e compatibilização de cabeçalhos OpenCV 4.x/5.x), geração de scripts auxiliares de renderização poligonal suavizada por Chaikin para as máscaras em `docs/ground_truth/`, estruturação de tabelas em Markdown/LaTeX e revisão textual de consolidação da entrega M3-A.
* **Materiais modificados com apoio da ferramenta:** `src/core/ImageProcessor.*`, `src/core/LesionClassifier.*`, `src/main.cpp`, `tests/test_dataset_io.cpp`, `CMakeLists.txt`, `docs/ground_truth/*_gt.png`, `docs/relatorio_m2.md`, `docs/relatorio_m3.md` e `README.md`.
* **Link da conversa:** Utilizada em sessões locais/IDE sem URL pública compartilhável.
* **Verificação e Responsabilidade dos Autores:** Todo o código C++ em `src/` e `tests/`, as $8$ máscaras de referência em `docs/ground_truth/` e todos os valores numéricos reportados nas tabelas das Seções 4, 5 e 6 foram compilados, inspecionados visualmente e verificados diretamente pelos integrantes por meio da execução real do binário `melanoma_pdi` e da suíte `ctest`.

---

## 12. Referências Bibliográficas

1. **GONZALEZ, Rafael C.; WOODS, Richard E.** *Digital Image Processing*. 4. ed. New York: Pearson, 2018.
2. **KIM, Chan-Il et al.** *Computer-Aided Diagnosis Algorithm for Classification of Malignant Melanoma Using Deep Neural Networks*. Sensors, v. 21, n. 16, p. 5551, 2021. DOI: [https://doi.org/10.3390/s21165551](https://doi.org/10.3390/s21165551).
3. **LEE, Tim et al.** *DullRazor: A software approach to hair removal from images*. Computers in Biology and Medicine, v. 27, n. 6, p. 533–543, 1997. DOI: [https://doi.org/10.1016/s0010-4825%2897%2900020-6](https://doi.org/10.1016/s0010-4825%2897%2900020-6).
4. **MITTAL, Bhavesh.** *Melanoma Cancer Dataset*. Kaggle, 2023. Disponível em: [https://www.kaggle.com/datasets/bhaveshmittal/melanoma-cancer-dataset/data](https://www.kaggle.com/datasets/bhaveshmittal/melanoma-cancer-dataset/data).
5. **NACHBAR, Franz et al.** *The ABCD rule of dermatoscopy: High prospective value in the diagnosis of doubtful melanocytic skin lesions*. Journal of the American Academy of Dermatology, v. 30, n. 4, p. 551–559, 1994. DOI: [https://doi.org/10.1016/s0190-9622%2894%2970061-3](https://doi.org/10.1016/s0190-9622%2894%2970061-3).
6. **OTSU, Nobuyuki.** *A Threshold Selection Method from Gray-Level Histograms*. IEEE Transactions on Systems, Man, and Cybernetics, v. 9, n. 1, p. 62–66, 1979.
7. **ROTHER, Carsten; KOLMOGOROV, Vladimir; BLAKE, Andrew.** *"GrabCut": interactive foreground extraction using iterated graph cuts*. ACM Transactions on Graphics (SIGGRAPH), v. 23, n. 3, p. 309–314, 2004.
8. **TELEA, Alexandru.** *An Image Inpainting Technique Based on the Fast Marching Method*. Journal of Graphics Tools, v. 9, n. 1, p. 23–34, 2004.
9. **OPENCV DEVELOPER TEAM.** *OpenCV Documentation (4.x / 5.x)*. OpenCV, 2024. Disponível em: [https://docs.opencv.org/](https://docs.opencv.org/).
