#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <opencv2/opencv.hpp>

#include "core/ImageProcessor.hpp"
#include "core/LesionClassifier.hpp"
#include "io/DatasetManager.hpp"

namespace {

bool runDatasetIntegrityTest(const std::filesystem::path& datasetRoot) {
    std::cout << "[TEST] Verificando presenca e contagem de arquivos do dataset...\n";
    std::cout << "       Caminho: " << datasetRoot.string() << "\n";

    const auto report = melanoma::io::DatasetManager::inspectDataset(datasetRoot);

    if (! report.hasAllDirectories()) {
        std::cout << "[INFO] Diretorios do dataset ainda nao baixados localmente (use scripts/download_dataset).\n";
        return true;
    }

    std::cout << "       train/Benign    : " << report.trainBenignCount
              << " (esperado: " << melanoma::io::DatasetManager::kExpectedTrainBenign << ")\n"
              << "       train/Malignant : " << report.trainMalignantCount
              << " (esperado: " << melanoma::io::DatasetManager::kExpectedTrainMalignant << ")\n"
              << "       test/Benign     : " << report.testBenignCount
              << " (esperado: " << melanoma::io::DatasetManager::kExpectedTestBenign << ")\n"
              << "       test/Malignant  : " << report.testMalignantCount
              << " (esperado: " << melanoma::io::DatasetManager::kExpectedTestMalignant << ")\n"
              << "       Total           : " << report.totalCount()
              << " (esperado: " << melanoma::io::DatasetManager::kExpectedTotal << ")\n";

    if (report.trainBenignCount != melanoma::io::DatasetManager::kExpectedTrainBenign ||
        report.trainMalignantCount != melanoma::io::DatasetManager::kExpectedTrainMalignant ||
        report.testBenignCount != melanoma::io::DatasetManager::kExpectedTestBenign ||
        report.testMalignantCount != melanoma::io::DatasetManager::kExpectedTestMalignant ||
        report.totalCount() != melanoma::io::DatasetManager::kExpectedTotal) {
        std::cerr << "[FAIL] Contagem de arquivos diverge do esperado no dataset.\n";
        return false;
    }

    std::cout << "[PASS] Dataset presente e integro com todas as "
              << report.totalCount() << " imagens de treino e teste.\n\n";
    return true;
}

bool runProcessingSmokeTest(const std::filesystem::path& datasetRoot) {
    std::cout << "[TEST] Verificando leitura de imagens e processamento OpenCV...\n";

    const auto report = melanoma::io::DatasetManager::inspectDataset(datasetRoot);
    if (! report.isValid()) {
        std::cout << "[INFO] Dataset nao baixado; pulando smoke test de processamento em lote.\n";
        return true;
    }

    constexpr std::size_t kSamplesPerClass = 3;
    const auto samples = melanoma::io::DatasetManager::listImages(datasetRoot, std::nullopt, kSamplesPerClass);
    const std::size_t expectedSamples = kSamplesPerClass * 4;

    if (samples.size() != expectedSamples) {
        std::cerr << "[FAIL] Quantidade de amostras listadas (" << samples.size()
                  << ") difere do esperado (" << expectedSamples << ").\n";
        return false;
    }

    for (const auto& entry : samples) {
        const cv::Mat image = melanoma::io::DatasetManager::loadImage(entry);
        if (image.empty()) {
            std::cerr << "[FAIL] Falha ao carregar matriz OpenCV para: " << entry.filePath.string() << "\n";
            return false;
        }

        const auto summary = melanoma::core::ImageProcessor::processBasic(entry, image);
        if (! summary.valid || ! summary.dimensionsStandard) {
            std::cerr << "[FAIL] Dimensoes invalidas para imagem ID " << summary.imageId
                      << ": " << summary.width << "x" << summary.height << "x" << summary.channels << "\n";
            return false;
        }

        if (summary.meanLuminance <= 0.0 || summary.meanLuminance >= 255.0 ||
            summary.stdDevLuminance <= 0.0) {
            std::cerr << "[FAIL] Estatisticas de luminancia invalidas para imagem ID "
                      << summary.imageId << "\n";
            return false;
        }
    }

    std::cout << "[PASS] Leitura e processamento OpenCV verificados com sucesso em "
              << samples.size() << " amostras.\n\n";
    return true;
}

bool runPipelineAlgorithmTest() {
    std::cout << "[TEST] Verificando algoritmos do Pipeline (Pelos, Segmentacao, Morfologia e Descritores ABCD)...\n";

    // Cria imagem sintetica de teste com lesao eliptica ligeiramente deslocada do centro (95, 105)
    // para validar que o alinhamento do centroide mantem a assimetria de uma elipse simetrica proxima de zero
    cv::Mat testImg(224, 224, CV_8UC3, cv::Scalar(180, 200, 230));
    cv::ellipse(testImg, cv::Point(95, 105), cv::Size(42, 28), 25.0, 0, 360, cv::Scalar(55, 70, 110), -1);

    // Mascara de referencia (ground-truth sintetico exato da elipse)
    cv::Mat groundTruthMask = cv::Mat::zeros(224, 224, CV_8UC1);
    cv::ellipse(groundTruthMask, cv::Point(95, 105), cv::Size(42, 28), 25.0, 0, 360, cv::Scalar(255), -1);

    // Linha escura simulando pelo fino sobreposto
    cv::line(testImg, cv::Point(35, 55), cv::Point(175, 155), cv::Scalar(15, 15, 15), 2);

    const auto result = melanoma::core::ImageProcessor::processPipeline(
        testImg, "synthetic_test", melanoma::io::DatasetSplit::Test, melanoma::io::LesionClass::Benign);

    if (! result.success) {
        std::cerr << "[FAIL] Pipeline falhou na imagem de teste sintetica.\n";
        return false;
    }

    if (result.artifacts.hairMask.empty() || cv::countNonZero(result.artifacts.hairMask) == 0) {
        std::cerr << "[FAIL] Deteccao de pelos multi-angular nao identificou a linha desenhada.\n";
        return false;
    }

    // Avaliacao quantitativa da qualidade de segmentacao (IoU / Jaccard e Dice)
    // Valida diretamente o metodo compareMasks em mascaras controladas e no pipeline
    const auto selfMetrics = melanoma::core::ImageProcessor::compareMasks(groundTruthMask, groundTruthMask);
    if (std::abs(selfMetrics.iou - 1.0) > 1e-6 || std::abs(selfMetrics.dice - 1.0) > 1e-6) {
        std::cerr << "[FAIL] compareMasks falhou na comparacao de identidade.\n";
        return false;
    }

    const auto segMetrics = melanoma::core::ImageProcessor::compareMasks(result.artifacts.finalMask, groundTruthMask);
    if (segMetrics.iou <= 0.40 || segMetrics.dice <= 0.55) {
        std::cerr << "[FAIL] Metricas de sobreposicao abaixo do esperado: IoU=" << segMetrics.iou
                  << ", Dice=" << segMetrics.dice << "\n";
        return false;
    }

    if (result.features.area <= 1000.0) {
        std::cerr << "[FAIL] Area segmentada muito baixa: " << result.features.area << "\n";
        return false;
    }

    if (result.features.compactness < 1.0) {
        std::cerr << "[FAIL] Compacidade matematicamente inconsistente (< 1.0): "
                  << result.features.compactness << "\n";
        return false;
    }

    if (result.features.circularity <= 0.0 || result.features.circularity > 1.0) {
        std::cerr << "[FAIL] Circularidade fora do dominio (0, 1]: "
                  << result.features.circularity << "\n";
        return false;
    }

    if (result.features.solidity <= 0.0 || result.features.solidity > 1.0) {
        std::cerr << "[FAIL] Solidez fora do dominio (0, 1]: "
                  << result.features.solidity << "\n";
        return false;
    }

    if (result.features.asymmetryIndex < 0.0 || result.features.asymmetryIndex > 0.25 ||
        result.features.asymmetryMajor < 0.0 || result.features.asymmetryMajor > 1.0 ||
        result.features.asymmetryMinor < 0.0 || result.features.asymmetryMinor > 1.0) {
        std::cerr << "[FAIL] Indice de assimetria incorreto para elipse simetrica deslocada: "
                  << result.features.asymmetryIndex << "\n";
        return false;
    }

    if (result.features.majorAxisPx < result.features.minorAxisPx || result.features.minorAxisPx <= 0.0) {
        std::cerr << "[FAIL] Eixos da elipse invalidos: major=" << result.features.majorAxisPx
                  << ", minor=" << result.features.minorAxisPx << "\n";
        return false;
    }

    if (result.colorFeatures.colorClusters < 1 || result.colorFeatures.colorClusters > 6) {
        std::cerr << "[FAIL] Quantificacao de cores ABCD fora do dominio [1, 6]: "
                  << result.colorFeatures.colorClusters << "\n";
        return false;
    }

    // Valida o calculo do escore ABCD e do classificador supervisionado SVM em amostras sinteticas
    const auto abcdScore = melanoma::core::LesionClassifier::computeAbcdScore(
        result.features, result.colorFeatures);
    if (abcdScore.totalScore <= 0.0 || abcdScore.asymmetrySubscore < 0.0 || abcdScore.asymmetrySubscore > 2.0) {
        std::cerr << "[FAIL] Escore de caracterizacao ABCD fora do dominio esperado: "
                  << abcdScore.totalScore << "\n";
        return false;
    }

    std::vector<melanoma::core::ClassifierSample> mockTrain;
    for (int i = 0; i < 6; ++i) {
        melanoma::core::ClassifierSample sBenign;
        sBenign.id = "b" + std::to_string(i);
        sBenign.groundTruthLabel = melanoma::io::LesionClass::Benign;
        sBenign.morph = result.features;
        sBenign.morph.asymmetryIndex = 0.06 + 0.01 * i;
        sBenign.morph.compactness = 1.25 + 0.02 * i;
        sBenign.color = result.colorFeatures;
        sBenign.color.colorClusters = 1;
        mockTrain.push_back(sBenign);

        melanoma::core::ClassifierSample sMal;
        sMal.id = "m" + std::to_string(i);
        sMal.groundTruthLabel = melanoma::io::LesionClass::Malignant;
        sMal.morph = result.features;
        sMal.morph.asymmetryIndex = 0.38 + 0.02 * i;
        sMal.morph.asymmetryMajor = 0.40;
        sMal.morph.asymmetryMinor = 0.36;
        sMal.morph.compactness = 3.80 + 0.1 * i;
        sMal.morph.circularity = 1.0 / sMal.morph.compactness;
        sMal.color = result.colorFeatures;
        sMal.color.colorClusters = 4;
        mockTrain.push_back(sMal);
    }

    melanoma::core::LesionClassifier clf;
    if (! clf.trainSvm(mockTrain, mockTrain)) {
        std::cerr << "[FAIL] Falha ao treinar classificador SVM nas amostras sinteticas.\n";
        return false;
    }
    const auto evalSvm = clf.evaluateSvm(mockTrain);
    const auto evalMinDist = clf.evaluateMinDist(mockTrain);
    if (evalSvm.accuracy < 0.85 || evalMinDist.accuracy < 0.85) {
        std::cerr << "[FAIL] Acuracia dos classificadores sinteticos abaixo do esperado: SVM="
                  << evalSvm.accuracy << ", MinDist=" << evalMinDist.accuracy << "\n";
        return false;
    }

    // Valida persistencia do modelo treinado (saveModel -> loadModel -> predicao cega identica)
    const std::filesystem::path tmpModel = std::filesystem::temp_directory_path() / "melanoma_test_model.yml";
    if (! clf.saveModel(tmpModel)) {
        std::cerr << "[FAIL] Falha ao salvar modelo treinado em disco.\n";
        return false;
    }
    melanoma::core::LesionClassifier reloadedClf;
    if (! reloadedClf.loadModel(tmpModel)) {
        std::cerr << "[FAIL] Falha ao recarregar modelo salvo do disco.\n";
        return false;
    }
    const auto evalReloaded = reloadedClf.evaluateSvm(mockTrain);
    std::error_code rmEc;
    std::filesystem::remove(tmpModel, rmEc);
    std::filesystem::remove(tmpModel.parent_path() / "melanoma_test_model_svm.yml", rmEc);
    if (std::abs(evalReloaded.accuracy - evalSvm.accuracy) > 1e-6) {
        std::cerr << "[FAIL] Modelo recarregado divergiu do modelo original.\n";
        return false;
    }

    // Valida isolamento de inferencia estritamente cega (BlindFeatureSample nao contem rotulo nem ID)
    std::vector<melanoma::core::BlindFeatureSample> blindBatch;
    std::vector<melanoma::io::LesionClass> separateTruth;
    for (const auto& s : mockTrain) {
        blindBatch.push_back({s.morph, s.color});
        separateTruth.push_back(s.groundTruthLabel);
    }
    const auto blindPreds = clf.predictSvmBatchBlind(blindBatch);
    const auto blindEval = melanoma::core::LesionClassifier::computeMetricsFromPredictions(blindPreds, separateTruth);
    if (blindEval.accuracy < 0.85) {
        std::cerr << "[FAIL] Inferencia estritamente cega divergiu da avaliacao padrao.\n";
        return false;
    }

    // Valida hash FNV-1a de imagem (deteccao de imagens duplicadas entre train/ e test/)
    const auto hashA = melanoma::core::LesionClassifier::computeImageHash(testImg);
    cv::Mat modifiedImg = testImg.clone();
    modifiedImg.at<cv::Vec3b>(10, 10) = cv::Vec3b(0, 0, 0);
    const auto hashB = melanoma::core::LesionClassifier::computeImageHash(modifiedImg);
    if (hashA == 0 || hashA == hashB) {
        std::cerr << "[FAIL] Hash FNV-1a falhou ao diferenciar matrizes de pixels distintas.\n";
        return false;
    }

    std::cout << "       [OK] Deteccao de pelos multi-angular identificou pixels de pelo.\n"
              << "       [OK] Segmentacao isolou a lesao central (IoU=" << segMetrics.iou
              << ", Dice=" << segMetrics.dice << ").\n"
              << "       [OK] Area=" << result.features.area << " px, Perimetro="
              << result.features.perimeter << " px, Compacidade=" << result.features.compactness << "\n"
              << "       [OK] Assimetria Biaxial=" << result.features.asymmetryIndex
              << ", Eixos=" << result.features.majorAxisPx << "x" << result.features.minorAxisPx
              << " px, Clusters de Cor=" << result.colorFeatures.colorClusters << "\n"
              << "[PASS] Algoritmos centrais de PDI e descritores ABCD verificados com sucesso!\n\n";

    return true;
}

bool runFailureModesTest() {
    std::cout << "[TEST] Verificando tratamento de situacoes de falha e entradas invalidas...\n";

    // 1. Imagem vazia
    const auto emptyRes = melanoma::core::ImageProcessor::processPipeline(cv::Mat(), "empty_img");
    if (emptyRes.success || emptyRes.features.valid || emptyRes.errorMessage.empty()) {
        std::cerr << "[FAIL] processPipeline deveria falhar com mensagem de erro em imagem vazia.\n";
        return false;
    }

    // 2. Imagem uniforme sem lesao
    cv::Mat uniformImg(224, 224, CV_8UC3, cv::Scalar(180, 180, 180));
    const auto uniformRes = melanoma::core::ImageProcessor::processPipeline(uniformImg, "uniform_img");
    if (uniformRes.success || uniformRes.features.valid) {
        std::cerr << "[FAIL] processPipeline deveria retornar success=false em imagem uniforme sem lesao.\n";
        return false;
    }

    // 3. compareMasks com entradas invalidas (vazias, dimensoes incompativeis e GT zerado)
    const auto emptyCmp = melanoma::core::ImageProcessor::compareMasks(cv::Mat(), cv::Mat());
    if (emptyCmp.valid || emptyCmp.iou != 0.0 || emptyCmp.dice != 0.0) {
        std::cerr << "[FAIL] compareMasks deveria retornar valid=false e metricas zeradas para mascaras vazias.\n";
        return false;
    }

    cv::Mat mask100 = cv::Mat::ones(100, 100, CV_8UC1) * 255;
    cv::Mat mask224 = cv::Mat::ones(224, 224, CV_8UC1) * 255;
    const auto mismatchCmp = melanoma::core::ImageProcessor::compareMasks(mask100, mask224);
    if (mismatchCmp.valid) {
        std::cerr << "[FAIL] compareMasks deveria retornar valid=false para dimensoes incompativeis.\n";
        return false;
    }

    cv::Mat zeroGt = cv::Mat::zeros(224, 224, CV_8UC1);
    const auto zeroGtCmp = melanoma::core::ImageProcessor::compareMasks(mask224, zeroGt);
    if (zeroGtCmp.valid) {
        std::cerr << "[FAIL] compareMasks deveria retornar valid=false quando a mascara de referencia e vazia.\n";
        return false;
    }

    // 4. loadModel com arquivo inexistente
    melanoma::core::LesionClassifier clf;
    if (clf.loadModel("caminho_inexistente_melanoma_999.yml") || clf.isTrained()) {
        std::cerr << "[FAIL] loadModel deveria retornar false e manter isTrained() == false para arquivo inexistente.\n";
        return false;
    }

    // 5. trainSvm com amostras insuficientes (< 4 amostras validas)
    if (clf.trainSvm({}) || clf.isTrained()) {
        std::cerr << "[FAIL] trainSvm deveria retornar false para vetor de treino vazio.\n";
        return false;
    }
    std::vector<melanoma::core::ClassifierSample> tinyTrain(2);
    if (clf.trainSvm(tinyTrain) || clf.isTrained()) {
        std::cerr << "[FAIL] trainSvm deveria retornar false para menos de 4 amostras validas.\n";
        return false;
    }

    // 6. DatasetManager::inspectDataset em diretorio inexistente
    const auto missingReport = melanoma::io::DatasetManager::inspectDataset("diretorio_inexistente_melanoma_999");
    if (missingReport.rootExists || missingReport.isValid()) {
        std::cerr << "[FAIL] inspectDataset deveria reportar rootExists=false e isValid=false para caminho inexistente.\n";
        return false;
    }

    std::cout << "[PASS] Todos os modos de falha e entradas invalidas foram tratados com seguranca!\n\n";
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path requestedDataset = "images/input";
    std::string mode = "all";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dataset" && i + 1 < argc) {
            requestedDataset = argv[++i];
        } else if (arg == "--test-dataset") {
            mode = "dataset";
        } else if (arg == "--test-processing") {
            mode = "processing";
        } else if (arg == "--test-pipeline") {
            mode = "pipeline";
        } else if (arg == "--test-failures") {
            mode = "failures";
        }
    }

    const std::filesystem::path execPath = (argc > 0 && argv[0] != nullptr)
                                               ? std::filesystem::path(argv[0])
                                               : std::filesystem::path{};
    const auto datasetRoot = melanoma::io::DatasetManager::resolveDatasetRoot(requestedDataset, execPath);

    bool ok = true;
    if (mode == "all" || mode == "pipeline") {
        ok = runPipelineAlgorithmTest() && ok;
    }
    if (mode == "all" || mode == "failures") {
        ok = runFailureModesTest() && ok;
    }
    if (mode == "all" || mode == "dataset") {
        ok = runDatasetIntegrityTest(datasetRoot) && ok;
    }
    if (mode == "all" || mode == "processing") {
        ok = runProcessingSmokeTest(datasetRoot) && ok;
    }

    return ok ? 0 : 1;
}
