#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

#include "core/ImageProcessor.hpp"
#include "core/LesionClassifier.hpp"
#include "io/DatasetManager.hpp"

namespace {

void printHelp(const char* progName) {
    std::cout << "Uso: " << progName << " [opcoes]\n\n"
              << "Segmentacao e Caracterizacao Morfologica e Cromatica (ABCD) de Lesoes Cutaneas (PDI - Nao Clinico)\n\n"
              << "Opcoes disponiveis:\n"
              << "  --image <path>             Processa uma unica imagem especifica\n"
              << "  --input-dir <path>         Processa todas as imagens encontradas no diretorio informado\n"
              << "  --dataset <path>           Caminho para a raiz do dataset (padrao: images/input)\n"
              << "  --samples <n>              Numero de amostras por classe ao ler o dataset (padrao: 2)\n"
              << "  --output-dir <path>        Diretorio para salvar saidas e artefatos (padrao: images/results)\n"
              << "  --gt-mask <path>           Mascara de referencia independente (ground-truth) para --image\n"
              << "  --gt-dir <path>            Diretorio com mascaras de referencia (<id>_gt.png) para avaliacao IoU/Dice\n"
              << "  --channel <lab|gray>       Canal para segmentacao (padrao: lab)\n"
              << "  --seg-method <otsu|grabcut> Metodo de segmentacao da lesao (padrao: otsu)\n"
              << "  --no-inpaint               Desativa a remocao de pelos (util para experimentos comparativos)\n"
              << "  --no-bilateral             Desativa o filtro bilateral pos-inpainting\n"
              << "  --no-vignette-filter       Desativa a supressao de vinhetamento e correcao de iluminacao\n"
              << "  --evaluate-classifier      Executa 4 iteracoes (Treino / Validacao / Teste Cego) COM vs SEM PDI\n"
              << "  --save-model <path.yml>    Salva o modelo treinado da Iteracao 4 (COM PDI) para uso em novas imagens\n"
              << "  --load-model <path.yml>    Carrega modelo salvo (.yml) para predizer novas imagens via --image/--input-dir\n"
              << "  --csv <path>               Caminho do arquivo CSV de metricas (padrao: <output-dir>/metrics.csv)\n"
              << "  -h, --help                 Exibe esta mensagem de ajuda\n\n"
              << "Exemplos:\n"
              << "  " << progName << " --input-dir docs/benchmark --gt-dir docs/ground_truth --output-dir images/results\n"
              << "  " << progName << " --dataset images/input --samples 60 --evaluate-classifier --save-model images/results/model.yml\n"
              << "  " << progName << " --image docs/benchmark/malignant_5603.jpg --load-model images/results/model.yml\n";
}

struct ImageItem {
    std::filesystem::path path;
    std::string id;
    melanoma::io::DatasetSplit split = melanoma::io::DatasetSplit::Test;
    melanoma::io::LesionClass label = melanoma::io::LesionClass::Benign;
};

melanoma::io::LesionClass inferClassFromId(const std::string& id) {
    if (id.find("malignant") != std::string::npos ||
        id.find("Malignant") != std::string::npos ||
        id.find("mal") != std::string::npos ||
        id == "7280") {
        return melanoma::io::LesionClass::Malignant;
    }
    return melanoma::io::LesionClass::Benign;
}

std::filesystem::path findGroundTruthMaskPath(const std::string& imageId,
                                              const std::filesystem::path& singleGtMask,
                                              const std::filesystem::path& gtDir) {
    if (! singleGtMask.empty() && std::filesystem::exists(singleGtMask)) {
        return singleGtMask;
    }
    if (! gtDir.empty() && std::filesystem::exists(gtDir)) {
        const std::vector<std::filesystem::path> candidates = {
            gtDir / (imageId + "_gt.png"),
            gtDir / (imageId + ".png"),
            gtDir / (imageId + "_mask.png")
        };
        for (const auto& c : candidates) {
            if (std::filesystem::exists(c)) {
                return c;
            }
        }
    }
    return {};
}

void initCsvFile(const std::filesystem::path& csvPath) {
    std::ofstream out(csvPath, std::ios::trunc);
    if (! out.is_open()) {
        std::cerr << "[AVISO] Nao foi possivel inicializar CSV em " << csvPath.string() << "\n";
        return;
    }

    out << "image_id,split,label,area_px,perimeter_px,compactness,circularity,solidity,"
        << "border_radial_var,equiv_diameter_px,major_axis_px,minor_axis_px,aspect_ratio,"
        << "asymmetry_major,asymmetry_minor,asymmetry_index,hu1,hu2,"
        << "color_clusters,lesion_mean_l,lesion_std_l,lesion_mean_a,lesion_std_a,"
        << "lesion_mean_bstar,lesion_std_bstar,lesion_mean_b,lesion_mean_g,lesion_mean_r,"
        << "abcd_score,predicted_pattern,gt_iou,gt_dice,gt_precision,gt_recall,gt_area_error,"
        << "bbox_x,bbox_y,bbox_w,bbox_h,success\n";
}

void appendMetricsToCsv(const std::filesystem::path& csvPath,
                        const ImageItem& item,
                        const melanoma::core::PipelineResult& result,
                        const melanoma::core::AbcdCharacterizationScore& abcdScore,
                        melanoma::io::LesionClass predictedPattern,
                        const melanoma::core::SegmentationComparisonMetrics& gtMetrics) {
    std::ofstream out(csvPath, std::ios::app);
    if (! out.is_open()) {
        std::cerr << "[AVISO] Nao foi possivel gravar no CSV em " << csvPath.string() << "\n";
        return;
    }

    const auto& f = result.features;
    const auto& c = result.colorFeatures;

    out << item.id << ","
        << melanoma::io::DatasetManager::toString(item.split) << ","
        << melanoma::io::DatasetManager::toString(item.label) << ","
        << std::fixed << std::setprecision(3)
        << f.area << ","
        << f.perimeter << ","
        << f.compactness << ","
        << f.circularity << ","
        << f.solidity << ","
        << f.borderRadialVariance << ","
        << f.equivalentDiameter << ","
        << f.majorAxisPx << ","
        << f.minorAxisPx << ","
        << f.aspectRatio << ","
        << f.asymmetryMajor << ","
        << f.asymmetryMinor << ","
        << f.asymmetryIndex << ","
        << f.huMoments[0] << ","
        << f.huMoments[1] << ","
        << c.colorClusters << ","
        << c.lesionMeanL << ","
        << c.lesionStdL << ","
        << c.lesionMeanA << ","
        << c.lesionStdA << ","
        << c.lesionMeanBStar << ","
        << c.lesionStdBStar << ","
        << c.lesionMeanB << ","
        << c.lesionMeanG << ","
        << c.lesionMeanR << ","
        << abcdScore.totalScore << ","
        << melanoma::io::DatasetManager::toString(predictedPattern) << ","
        << (gtMetrics.valid ? gtMetrics.iou : -1.0) << ","
        << (gtMetrics.valid ? gtMetrics.dice : -1.0) << ","
        << (gtMetrics.valid ? gtMetrics.precision : -1.0) << ","
        << (gtMetrics.valid ? gtMetrics.recall : -1.0) << ","
        << (gtMetrics.valid ? gtMetrics.relativeAreaError : -1.0) << ","
        << f.boundingBox.x << ","
        << f.boundingBox.y << ","
        << f.boundingBox.width << ","
        << f.boundingBox.height << ","
        << (result.success ? "1" : "0") << "\n";
}

struct IterationSummary {
    int iterationIndex = 0;
    std::string trainModeLabel;
    std::string testModeLabel;
    double calibratedAbcdThreshold = 4.75;
    double selectedSvmC = 0.02;
    melanoma::core::ClassificationMetrics abcdTrainMetrics;
    melanoma::core::ClassificationMetrics abcdValMetrics;
    melanoma::core::ClassificationMetrics abcdBlindTestMetrics;
    melanoma::core::ClassificationMetrics minDistTrainMetrics;
    melanoma::core::ClassificationMetrics minDistValMetrics;
    melanoma::core::ClassificationMetrics minDistBlindTestMetrics;
    melanoma::core::ClassificationMetrics svmTrainMetrics;
    melanoma::core::ClassificationMetrics svmValMetrics;
    melanoma::core::ClassificationMetrics svmBlindTestMetrics;
};

void printConfusionBox(const std::string& modelName,
                       const melanoma::core::ClassificationMetrics& trainM,
                       const melanoma::core::ClassificationMetrics& valM,
                       const melanoma::core::ClassificationMetrics& testM) {
    const int trainCorrect = trainM.truePositives + trainM.trueNegatives;
    const int valCorrect = valM.truePositives + valM.trueNegatives;
    const int testCorrect = testM.truePositives + testM.trueNegatives;
    const int totalBenignTest = testM.trueNegatives + testM.falsePositives;
    const int totalMalTest = testM.truePositives + testM.falseNegatives;
    const double genGapPct = (trainM.accuracy - testM.accuracy) * 100.0;

    std::cout << "  [" << modelName << "]\n"
              << std::fixed << std::setprecision(1)
              << "    Treino Visivel (75% train) : " << std::setw(3) << trainCorrect << " / " << trainM.totalEvaluated
              << " acertos (" << std::setw(5) << (trainM.accuracy * 100.0) << "%) "
              << "| Sens=" << (trainM.sensitivity * 100.0) << "%, Spec=" << (trainM.specificity * 100.0)
              << "%, F1=" << std::setprecision(3) << trainM.f1Score << "\n"
              << std::setprecision(1)
              << "    Validacao      (25% train) : " << std::setw(3) << valCorrect << " / " << valM.totalEvaluated
              << " acertos (" << std::setw(5) << (valM.accuracy * 100.0) << "%) "
              << "| Sens=" << (valM.sensitivity * 100.0) << "%, Spec=" << (valM.specificity * 100.0)
              << "%, F1=" << std::setprecision(3) << valM.f1Score << "\n"
              << std::setprecision(1)
              << "    Teste Cego     (test/)     : " << std::setw(3) << testCorrect << " / " << testM.totalEvaluated
              << " acertos (" << std::setw(5) << (testM.accuracy * 100.0) << "%) "
              << "| Benign: " << testM.trueNegatives << "/" << totalBenignTest
              << " | Malignant: " << testM.truePositives << "/" << totalMalTest
              << " | F1=" << std::setprecision(3) << testM.f1Score << "\n"
              << std::setprecision(1)
              << "    Gap de Generalizacao       : " << (genGapPct >= 0.0 ? "+" : "") << genGapPct << "% "
              << (std::abs(genGapPct) <= 15.0 ? "[OK - Sem sobreajuste severo]" : "[AVISO - Gap elevado]") << "\n"
              << "    Matriz de Confusao (Teste Cego, N=" << testM.totalEvaluated << "):\n"
              << "                         | Pred: Benign | Pred: Malignant | Acertos por Classe\n"
              << "      -------------------+--------------+-----------------+--------------------\n"
              << "      Real: Benign       | " << std::setw(6) << testM.trueNegatives << " (TN)  | "
              << std::setw(8) << testM.falsePositives << " (FP)   | "
              << testM.trueNegatives << " / " << totalBenignTest << " (" << (testM.specificity * 100.0) << "%)\n"
              << "      Real: Malignant    | " << std::setw(6) << testM.falseNegatives << " (FN)  | "
              << std::setw(8) << testM.truePositives << " (TP)   | "
              << testM.truePositives << " / " << totalMalTest << " (" << (testM.sensitivity * 100.0) << "%)\n\n";
}

void writeIterationsCsv(const std::filesystem::path& csvPath,
                        const std::vector<IterationSummary>& summaries) {
    std::ofstream out(csvPath, std::ios::trunc);
    if (! out.is_open()) {
        std::cerr << "[AVISO] Nao foi possivel salvar CSV das iteracoes em " << csvPath.string() << "\n";
        return;
    }

    out << "iteration,train_mode,test_mode,classifier,split,tp,tn,fp,fn,total,accuracy,sensitivity,specificity,precision,f1_score\n";
    auto writeRow = [&](int iter, const std::string& tr, const std::string& te,
                        const std::string& clf, const std::string& split,
                        const melanoma::core::ClassificationMetrics& m) {
        out << iter << "," << tr << "," << te << "," << clf << "," << split << ","
            << m.truePositives << "," << m.trueNegatives << ","
            << m.falsePositives << "," << m.falseNegatives << "," << m.totalEvaluated << ","
            << std::fixed << std::setprecision(4)
            << m.accuracy << "," << m.sensitivity << "," << m.specificity << ","
            << m.precision << "," << m.f1Score << "\n";
    };

    for (const auto& s : summaries) {
        writeRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel, "ABCD_Calibrated", "Train", s.abcdTrainMetrics);
        writeRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel, "ABCD_Calibrated", "Validation", s.abcdValMetrics);
        writeRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel, "ABCD_Calibrated", "Test_Blind", s.abcdBlindTestMetrics);
        writeRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel, "MinDist_Prototype", "Train", s.minDistTrainMetrics);
        writeRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel, "MinDist_Prototype", "Validation", s.minDistValMetrics);
        writeRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel, "MinDist_Prototype", "Test_Blind", s.minDistBlindTestMetrics);
        writeRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel, "SVM_Linear", "Train", s.svmTrainMetrics);
        writeRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel, "SVM_Linear", "Validation", s.svmValMetrics);
        writeRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel, "SVM_Linear", "Test_Blind", s.svmBlindTestMetrics);
    }
}

void runClassifierEvaluation(const std::filesystem::path& datasetPath,
                             std::size_t samplesPerClass,
                             const std::filesystem::path& outputDir,
                             const std::filesystem::path& saveModelPath) {
    const auto report = melanoma::io::DatasetManager::inspectDataset(datasetPath);
    if (! report.isValid()) {
        std::cerr << "[AVISO] Dataset completo nao disponivel em " << datasetPath.string()
                  << " para avaliacao train/val/test em 4 iteracoes.\n";
        return;
    }

    // Divisao estrita em 3 vias (Treino / Validacao / Teste Cego) por classe:
    // De `nTrainTotal` amostras da particao train/, 75% vao para TREINO e 25% para VALIDACAO.
    const std::size_t nTrainTotalPerClass = std::max<std::size_t>(16, samplesPerClass);
    const std::size_t nValPerClass = std::max<std::size_t>(4, nTrainTotalPerClass / 4);
    const std::size_t nTrainPerClass = nTrainTotalPerClass - nValPerClass;
    const std::size_t nTestPerClass = std::max<std::size_t>(12, samplesPerClass);

    std::cout << "\n===========================================================================================================\n"
              << " EXPERIMENTO EM 4 ITERACOES: DIVISAO 3 VIAS (TREINO / VALIDACAO / TESTE CEGO)\n"
              << " Intercalando COM e SEM Tratamentos de PDI (DullRazor, Bilateral, FoV/Vinheta, L*a*b*)\n"
              << " Nota: Avaliacao experimental de padroes de imagem (Carater Estritamente Nao Clinico)\n"
              << "===========================================================================================================\n";

    const auto allTrainEntries = melanoma::io::DatasetManager::listImages(
        datasetPath, melanoma::io::DatasetSplit::Train, nTrainTotalPerClass);
    const auto testEntries = melanoma::io::DatasetManager::listImages(
        datasetPath, melanoma::io::DatasetSplit::Test, nTestPerClass);

    // Separa deterministicamente allTrainEntries em Treino (75%) e Validacao (25%) balanceados por classe
    std::vector<melanoma::io::ImageEntry> trainEntries;
    std::vector<melanoma::io::ImageEntry> valEntries;
    std::size_t benSeen = 0;
    std::size_t malSeen = 0;
    for (const auto& e : allTrainEntries) {
        if (e.label == melanoma::io::LesionClass::Benign) {
            if (benSeen < nTrainPerClass) trainEntries.push_back(e);
            else valEntries.push_back(e);
            ++benSeen;
        } else {
            if (malSeen < nTrainPerClass) trainEntries.push_back(e);
            else valEntries.push_back(e);
            ++malSeen;
        }
    }

    // Carrega imagens em memoria e calcula hashes FNV-1a para auditoria anti-vazamento entre as 3 particoes
    auto loadAndHash = [](const std::vector<melanoma::io::ImageEntry>& entries,
                          std::vector<cv::Mat>& imgs,
                          std::vector<std::uint64_t>& hashes) {
        imgs.reserve(entries.size());
        hashes.reserve(entries.size());
        for (const auto& e : entries) {
            cv::Mat img = melanoma::io::DatasetManager::loadImage(e);
            hashes.push_back(melanoma::core::LesionClassifier::computeImageHash(img));
            imgs.push_back(std::move(img));
        }
    };

    std::vector<cv::Mat> trainImages, valImages, testImages;
    std::vector<std::uint64_t> trainHashes, valHashes, testHashes;
    loadAndHash(trainEntries, trainImages, trainHashes);
    loadAndHash(valEntries, valImages, valHashes);
    loadAndHash(testEntries, testImages, testHashes);

    // Para o conjunto de TESTE CEGO, mantemos os rotulos verdadeiros num vetor SEPARADO (`blindGroundTruth`)
    // que NUNCA e passado ao processador de imagem nem ao classificador durante a inferencia!
    std::vector<melanoma::io::LesionClass> blindGroundTruth;
    blindGroundTruth.reserve(testEntries.size());
    for (const auto& e : testEntries) {
        blindGroundTruth.push_back(e.label);
    }

    // 1. Auditoria de Integridade das 3 Particoes e Isolamento do Teste Cego (Anti-Vazamento / Anti-Decoracao)
    const auto integrity = melanoma::core::LesionClassifier::verifyThreeWayDisjointness(
        trainEntries, trainHashes, valEntries, valHashes, testEntries, testHashes);

    std::cout << "[AUDITORIA DE INTEGRIDADE (TREINO / VALIDACAO / TESTE CEGO) & ANTI-VAZAMENTO]\n"
              << "  -> Particao de Treino    (75% train/) : " << integrity.trainCount << " imagens (ajuste de Z-score, prototipos e SVM)\n"
              << "  -> Particao de Validacao (25% train/) : " << integrity.validationCount << " imagens (calibracao de limiar ABCD e C da SVM)\n"
              << "  -> Particao Teste Cego   (test/)      : " << integrity.testCount << " imagens (avaliacao final estritamente cega)\n"
              << "  -> Sobreposicao de caminhos de arquivo: " << integrity.overlappingPaths
              << (integrity.overlappingPaths == 0 ? " [OK]" : " [ALERTA]") << "\n"
              << "  -> Imagens duplicadas (Hash FNV-1a)   : " << integrity.duplicateImageHashes
              << (integrity.duplicateImageHashes == 0 ? " [OK]" : " [ALERTA]") << "\n"
              << "  -> Isolamento de Rotulo no Teste Cego : ID anonimizado ('blind_sample'), rotulo ocultado na inferencia [OK]\n"
              << "-----------------------------------------------------------------------------------------------------------\n";

    // Configuracao A: SEM Tratamentos de PDI (Baseline Bruto: Grayscale Otsu, sem DullRazor, sem Bilateral, sem FoV/Vinheta)
    melanoma::core::HairRemovalOptions rawHair;
    rawHair.enabled = false;
    rawHair.applyBilateral = false;
    melanoma::core::SegmentationOptions rawSeg;
    rawSeg.channel = melanoma::core::SegmentationChannel::Grayscale;
    rawSeg.method = melanoma::core::SegmentationMethod::Otsu;
    rawSeg.suppressVignette = false;

    // Configuracao B: COM Tratamentos Completos de PDI (DullRazor 2-Stage + Telea + Bilateral + FoV/Flat-Field + CIE L*a*b*)
    melanoma::core::HairRemovalOptions treatedHair;
    treatedHair.enabled = true;
    treatedHair.applyBilateral = true;
    melanoma::core::SegmentationOptions treatedSeg;
    treatedSeg.channel = melanoma::core::SegmentationChannel::LabL;
    treatedSeg.method = melanoma::core::SegmentationMethod::Otsu;
    treatedSeg.suppressVignette = true;

    std::cout << "Extraindo descritores ABCD nos dois modos (SEM PDI e COM PDI) para Treino, Validacao e Teste Cego...\n";

    auto extractLabeledSet = [](const std::vector<melanoma::io::ImageEntry>& entries,
                                const std::vector<cv::Mat>& images,
                                const melanoma::core::HairRemovalOptions& hOpt,
                                const melanoma::core::SegmentationOptions& sOpt) {
        std::vector<melanoma::core::ClassifierSample> out;
        out.reserve(images.size());
        for (std::size_t i = 0; i < images.size(); ++i) {
            if (images[i].empty()) continue;
            const auto res = melanoma::core::ImageProcessor::processPipeline(
                images[i], entries[i].id, entries[i].split, entries[i].label, hOpt, sOpt);
            out.push_back({entries[i].id, entries[i].split, entries[i].label,
                           res.features, res.colorFeatures});
        }
        return out;
    };

    // Extracao ESTRITAMENTE CEGA: nenhum ID real, caminho ou rotulo verdadeiro entra no pipeline de PDI!
    auto extractBlindTestSet = [&](const melanoma::core::HairRemovalOptions& hOpt,
                                   const melanoma::core::SegmentationOptions& sOpt,
                                   std::vector<bool>& validOut) {
        std::vector<melanoma::core::BlindFeatureSample> out;
        out.reserve(testImages.size());
        validOut.clear();
        validOut.reserve(testImages.size());
        for (std::size_t i = 0; i < testImages.size(); ++i) {
            if (testImages[i].empty()) {
                out.push_back({});
                validOut.push_back(false);
                continue;
            }
            const auto res = melanoma::core::ImageProcessor::processPipeline(
                testImages[i], "blind_sample", melanoma::io::DatasetSplit::Test,
                melanoma::io::LesionClass::Benign, hOpt, sOpt);
            out.push_back({res.features, res.colorFeatures});
            validOut.push_back(res.features.valid);
        }
        return out;
    };

    const auto trainRaw = extractLabeledSet(trainEntries, trainImages, rawHair, rawSeg);
    const auto valRaw = extractLabeledSet(valEntries, valImages, rawHair, rawSeg);
    const auto trainPdi = extractLabeledSet(trainEntries, trainImages, treatedHair, treatedSeg);
    const auto valPdi = extractLabeledSet(valEntries, valImages, treatedHair, treatedSeg);

    std::vector<bool> testRawValid, testPdiValid;
    const auto blindTestRaw = extractBlindTestSet(rawHair, rawSeg, testRawValid);
    const auto blindTestPdi = extractBlindTestSet(treatedHair, treatedSeg, testPdiValid);

    // 2. Controle Negativo (Teste de Permutacao de Rotulos):
    std::vector<melanoma::core::ClassifierSample> shuffledTrain = trainPdi;
    std::vector<melanoma::io::LesionClass> permLabels;
    permLabels.reserve(shuffledTrain.size());
    for (const auto& s : shuffledTrain) permLabels.push_back(s.groundTruthLabel);
    std::mt19937 rng(42);
    std::shuffle(permLabels.begin(), permLabels.end(), rng);
    for (std::size_t i = 0; i < shuffledTrain.size(); ++i) {
        shuffledTrain[i].groundTruthLabel = permLabels[i];
    }
    melanoma::core::LesionClassifier nullControlClf;
    nullControlClf.trainSvm(shuffledTrain);
    const auto nullPreds = nullControlClf.predictSvmBatchBlind(blindTestPdi);
    const auto nullMetrics = melanoma::core::LesionClassifier::computeMetricsFromPredictions(
        nullPreds, blindGroundTruth, testPdiValid);

    std::cout << std::fixed << std::setprecision(1)
              << "[CONTROLE NEGATIVO — TESTE DE PERMUTACAO DE ROTULOS (ANTI-PEEKING)]\n"
              << "  -> SVM treinada com rotulos embaralhados -> Teste Cego: "
              << (nullMetrics.truePositives + nullMetrics.trueNegatives) << " / " << nullMetrics.totalEvaluated
              << " acertos (" << (nullMetrics.accuracy * 100.0) << "%; esperado ~50% ao acaso) "
              << ((nullMetrics.accuracy >= 0.30 && nullMetrics.accuracy <= 0.68) ? "[OK]\n" : "[VERIFICAR]\n");

    // 3. Execucao das 4 Iteracoes Intercaladas (Treino + Validacao x Teste Cego)
    struct PlanItem {
        int index;
        std::string trainLabel;
        std::string testLabel;
        const std::vector<melanoma::core::ClassifierSample>* trainSet;
        const std::vector<melanoma::core::ClassifierSample>* valSet;
        const std::vector<melanoma::core::BlindFeatureSample>* blindTestSet;
        const std::vector<bool>* testValidMask;
    };

    const std::vector<PlanItem> iterations = {
        {1, "SEM_PDI", "SEM_PDI", &trainRaw, &valRaw, &blindTestRaw, &testRawValid},
        {2, "SEM_PDI", "COM_PDI", &trainRaw, &valRaw, &blindTestPdi, &testPdiValid},
        {3, "COM_PDI", "SEM_PDI", &trainPdi, &valPdi, &blindTestRaw, &testRawValid},
        {4, "COM_PDI", "COM_PDI", &trainPdi, &valPdi, &blindTestPdi, &testPdiValid}
    };

    std::vector<IterationSummary> summaries;
    summaries.reserve(4);
    melanoma::core::LesionClassifier finalPdiModel;

    for (const auto& it : iterations) {
        IterationSummary sum;
        sum.iterationIndex = it.index;
        sum.trainModeLabel = it.trainLabel;
        sum.testModeLabel = it.testLabel;

        // A. Treinamento (75%) + Calibracao de hiperparametros na Validacao (25%) — Teste Cego 100% intocado!
        melanoma::core::LesionClassifier clf;
        clf.trainSvm(*it.trainSet, *it.valSet);

        sum.calibratedAbcdThreshold = clf.calibratedAbcdThreshold();
        sum.selectedSvmC = clf.selectedSvmC();

        sum.abcdTrainMetrics = melanoma::core::LesionClassifier::evaluateAbcdBaseline(*it.trainSet, sum.calibratedAbcdThreshold);
        sum.abcdValMetrics = melanoma::core::LesionClassifier::evaluateAbcdBaseline(*it.valSet, sum.calibratedAbcdThreshold);
        sum.minDistTrainMetrics = clf.evaluateMinDist(*it.trainSet);
        sum.minDistValMetrics = clf.evaluateMinDist(*it.valSet);
        sum.svmTrainMetrics = clf.evaluateSvm(*it.trainSet);
        sum.svmValMetrics = clf.evaluateSvm(*it.valSet);

        // B. Inferencia ESTRITAMENTE CEGA (os modelos nunca veem `blindGroundTruth`)
        const auto abcdBlindPreds = melanoma::core::LesionClassifier::predictAbcdBatchBlind(
            *it.blindTestSet, sum.calibratedAbcdThreshold);
        const auto minDistBlindPreds = clf.predictMinDistBatchBlind(*it.blindTestSet);
        const auto svmBlindPreds = clf.predictSvmBatchBlind(*it.blindTestSet);

        // C. Abertura do gabarito somente APOS todas as predicoes cegas serem finalizadas
        sum.abcdBlindTestMetrics = melanoma::core::LesionClassifier::computeMetricsFromPredictions(
            abcdBlindPreds, blindGroundTruth, *it.testValidMask);
        sum.minDistBlindTestMetrics = melanoma::core::LesionClassifier::computeMetricsFromPredictions(
            minDistBlindPreds, blindGroundTruth, *it.testValidMask);
        sum.svmBlindTestMetrics = melanoma::core::LesionClassifier::computeMetricsFromPredictions(
            svmBlindPreds, blindGroundTruth, *it.testValidMask);

        if (it.index == 4) {
            finalPdiModel = clf;
        }

        summaries.push_back(sum);

        // D. Resumo visual detalhado ao final de CADA iteracao
        std::cout << "\n===========================================================================================================\n"
                  << " ITERACAO " << it.index << "/4  |  TREINO+VAL: [" << it.trainLabel
                  << "]  --->  TESTE CEGO: [" << it.testLabel << "]\n"
                  << "===========================================================================================================\n";
        std::ostringstream abcdTitle, svmTitle;
        abcdTitle << "1. Classificador ABCD Calibrado na Validacao (Limiar = "
                  << std::fixed << std::setprecision(2) << sum.calibratedAbcdThreshold << ")";
        svmTitle << "3. Classificador Supervisionado SVM Linear (C selecionado na Validacao = "
                 << std::fixed << std::setprecision(3) << sum.selectedSvmC << ")";

        printConfusionBox(abcdTitle.str(), sum.abcdTrainMetrics, sum.abcdValMetrics, sum.abcdBlindTestMetrics);
        printConfusionBox("2. Classificador de Distancia Minima (Prototipos Medios Z-Score — Gonzalez & Woods)",
                          sum.minDistTrainMetrics, sum.minDistValMetrics, sum.minDistBlindTestMetrics);
        printConfusionBox(svmTitle.str(), sum.svmTrainMetrics, sum.svmValMetrics, sum.svmBlindTestMetrics);
    }

    // 4. Tabela Comparativa Final das 4 Iteracoes + Ganho Liquido dos Tratamentos de PDI
    std::cout << "\n==================================================================================================================\n"
              << " RESUMO COMPARATIVO FINAL — 4 ITERACOES INTERCALADAS (ACERTOS NO TESTE CEGO: X DE Y DETECCOES)\n"
              << "==================================================================================================================\n"
              << std::left
              << std::setw(6)  << "Iter"
              << std::setw(9)  << "Treino"
              << std::setw(9)  << "Teste"
              << std::setw(18) << "Modelo"
              << std::setw(12) << "Acertos"
              << std::setw(9)  << "Cego(%)"
              << std::setw(11) << "Benign"
              << std::setw(11) << "Malignant"
              << std::setw(9)  << "Val(%)"
              << std::setw(10) << "Treino(%)"
              << "F1\n"
              << "------------------------------------------------------------------------------------------------------------------\n";

    auto printSummaryRow = [](int iter, const std::string& tr, const std::string& te,
                              const std::string& model,
                              const melanoma::core::ClassificationMetrics& trM,
                              const melanoma::core::ClassificationMetrics& valM,
                              const melanoma::core::ClassificationMetrics& teM) {
        const int correct = teM.truePositives + teM.trueNegatives;
        const int totalBen = teM.trueNegatives + teM.falsePositives;
        const int totalMal = teM.truePositives + teM.falseNegatives;

        std::ostringstream hitsStr, benStr, malStr;
        hitsStr << correct << " / " << teM.totalEvaluated;
        benStr << teM.trueNegatives << " / " << totalBen;
        malStr << teM.truePositives << " / " << totalMal;

        std::cout << std::fixed
                  << std::left << std::setw(6)  << iter
                  << std::setw(9)  << tr
                  << std::setw(9)  << te
                  << std::setw(18) << model
                  << std::setw(12) << hitsStr.str()
                  << std::setprecision(1)
                  << std::setw(9)  << (teM.accuracy * 100.0)
                  << std::setw(11) << benStr.str()
                  << std::setw(11) << malStr.str()
                  << std::setw(9)  << (valM.accuracy * 100.0)
                  << std::setw(10) << (trM.accuracy * 100.0)
                  << std::setprecision(3) << teM.f1Score << "\n";
    };

    for (const auto& s : summaries) {
        printSummaryRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel,
                        "ABCD_Calibrado", s.abcdTrainMetrics, s.abcdValMetrics, s.abcdBlindTestMetrics);
        printSummaryRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel,
                        "Distancia_Minima", s.minDistTrainMetrics, s.minDistValMetrics, s.minDistBlindTestMetrics);
        printSummaryRow(s.iterationIndex, s.trainModeLabel, s.testModeLabel,
                        "SVM_Linear", s.svmTrainMetrics, s.svmValMetrics, s.svmBlindTestMetrics);
    }

    const auto& iter1 = summaries[0];
    const auto& iter4 = summaries[3];
    const int dAbcdHits = (iter4.abcdBlindTestMetrics.truePositives + iter4.abcdBlindTestMetrics.trueNegatives) -
                          (iter1.abcdBlindTestMetrics.truePositives + iter1.abcdBlindTestMetrics.trueNegatives);
    const int dMinHits = (iter4.minDistBlindTestMetrics.truePositives + iter4.minDistBlindTestMetrics.trueNegatives) -
                         (iter1.minDistBlindTestMetrics.truePositives + iter1.minDistBlindTestMetrics.trueNegatives);
    const int dSvmHits = (iter4.svmBlindTestMetrics.truePositives + iter4.svmBlindTestMetrics.trueNegatives) -
                         (iter1.svmBlindTestMetrics.truePositives + iter1.svmBlindTestMetrics.trueNegatives);

    const double dAbcdAcc = (iter4.abcdBlindTestMetrics.accuracy - iter1.abcdBlindTestMetrics.accuracy) * 100.0;
    const double dAbcdF1 = iter4.abcdBlindTestMetrics.f1Score - iter1.abcdBlindTestMetrics.f1Score;
    const double dMinAcc = (iter4.minDistBlindTestMetrics.accuracy - iter1.minDistBlindTestMetrics.accuracy) * 100.0;
    const double dMinF1 = iter4.minDistBlindTestMetrics.f1Score - iter1.minDistBlindTestMetrics.f1Score;
    const double dSvmAcc = (iter4.svmBlindTestMetrics.accuracy - iter1.svmBlindTestMetrics.accuracy) * 100.0;
    const double dSvmF1 = iter4.svmBlindTestMetrics.f1Score - iter1.svmBlindTestMetrics.f1Score;

    std::cout << "------------------------------------------------------------------------------------------------------------------\n"
              << std::fixed << std::setprecision(1)
              << "GANHO LIQUIDO DOS TRATAMENTOS DE PDI (Iteracao 4 [COM->COM] vs. Iteracao 1 [SEM->SEM]):\n"
              << "  -> ABCD Calibrado   : " << (dAbcdHits >= 0 ? "+" : "") << dAbcdHits << " deteccoes corretas ("
              << (dAbcdAcc >= 0.0 ? "+" : "") << dAbcdAcc << "%)  |  Delta F1 = "
              << std::setprecision(3) << (dAbcdF1 >= 0.0 ? "+" : "") << dAbcdF1 << "\n"
              << std::setprecision(1)
              << "  -> Distancia Minima : " << (dMinHits >= 0 ? "+" : "") << dMinHits << " deteccoes corretas ("
              << (dMinAcc >= 0.0 ? "+" : "") << dMinAcc << "%)  |  Delta F1 = "
              << std::setprecision(3) << (dMinF1 >= 0.0 ? "+" : "") << dMinF1 << "\n"
              << std::setprecision(1)
              << "  -> SVM Linear       : " << (dSvmHits >= 0 ? "+" : "") << dSvmHits << " deteccoes corretas ("
              << (dSvmAcc >= 0.0 ? "+" : "") << dSvmAcc << "%)  |  Delta F1 = "
              << std::setprecision(3) << (dSvmF1 >= 0.0 ? "+" : "") << dSvmF1 << "\n";

    std::error_code ec;
    std::filesystem::create_directories(outputDir, ec);
    const std::filesystem::path iterCsvPath = outputDir / "classification_iterations.csv";
    writeIterationsCsv(iterCsvPath, summaries);
    std::cout << "  -> CSV consolidado salvo em: " << iterCsvPath.string() << "\n";

    if (! saveModelPath.empty()) {
        if (finalPdiModel.saveModel(saveModelPath)) {
            std::cout << "  -> Modelo treinado (Iteracao 4 - COM PDI) salvo em: " << saveModelPath.string() << "\n";
        } else {
            std::cerr << "  [AVISO] Falha ao salvar modelo em: " << saveModelPath.string() << "\n";
        }
    }
    std::cout << "==================================================================================================================\n";
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path datasetPath = "images/input";
    std::filesystem::path singleImagePath;
    std::filesystem::path inputDirPath;
    std::filesystem::path outputDir = "images/results";
    std::filesystem::path singleGtMaskPath;
    std::filesystem::path gtDirPath;
    std::filesystem::path saveModelPath;
    std::filesystem::path loadModelPath;
    std::filesystem::path csvPath;
    std::size_t samplesPerClass = 2;
    bool evaluateClassifierMode = false;

    melanoma::core::HairRemovalOptions hairOptions;
    melanoma::core::SegmentationOptions segOptions;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printHelp(argv[0]);
            return 0;
        } else if (arg == "--dataset" && i + 1 < argc) {
            datasetPath = argv[++i];
        } else if (arg == "--image" && i + 1 < argc) {
            singleImagePath = argv[++i];
        } else if (arg == "--input-dir" && i + 1 < argc) {
            inputDirPath = argv[++i];
        } else if (arg == "--output-dir" && i + 1 < argc) {
            outputDir = argv[++i];
        } else if (arg == "--gt-mask" && i + 1 < argc) {
            singleGtMaskPath = argv[++i];
        } else if (arg == "--gt-dir" && i + 1 < argc) {
            gtDirPath = argv[++i];
        } else if (arg == "--save-model" && i + 1 < argc) {
            saveModelPath = argv[++i];
        } else if (arg == "--load-model" && i + 1 < argc) {
            loadModelPath = argv[++i];
        } else if (arg == "--csv" && i + 1 < argc) {
            csvPath = argv[++i];
        } else if (arg == "--samples" && i + 1 < argc) {
            samplesPerClass = static_cast<std::size_t>(std::stoul(argv[++i]));
        } else if (arg == "--channel" && i + 1 < argc) {
            std::string ch = argv[++i];
            if (ch == "gray" || ch == "grayscale") {
                segOptions.channel = melanoma::core::SegmentationChannel::Grayscale;
            } else {
                segOptions.channel = melanoma::core::SegmentationChannel::LabL;
            }
        } else if (arg == "--seg-method" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "grabcut") {
                segOptions.method = melanoma::core::SegmentationMethod::GrabCut;
            } else {
                segOptions.method = melanoma::core::SegmentationMethod::Otsu;
            }
        } else if (arg == "--no-inpaint") {
            hairOptions.enabled = false;
        } else if (arg == "--no-bilateral") {
            hairOptions.applyBilateral = false;
        } else if (arg == "--no-vignette-filter") {
            segOptions.suppressVignette = false;
        } else if (arg == "--evaluate-classifier") {
            evaluateClassifierMode = true;
        }
    }

    const std::filesystem::path execPath = (argc > 0 && argv[0] != nullptr)
                                               ? std::filesystem::path(argv[0])
                                               : std::filesystem::path{};
    datasetPath = melanoma::io::DatasetManager::resolveDatasetRoot(datasetPath, execPath);

    std::filesystem::path projectRoot = std::filesystem::current_path();
    if (! std::filesystem::exists(projectRoot / "docs" / "7280.jpg")) {
        if (! datasetPath.empty() && std::filesystem::exists(datasetPath.parent_path().parent_path() / "docs" / "7280.jpg")) {
            projectRoot = datasetPath.parent_path().parent_path();
        } else if (! datasetPath.empty() && std::filesystem::exists(datasetPath.parent_path() / "docs" / "7280.jpg")) {
            projectRoot = datasetPath.parent_path();
        } else if (! execPath.empty() && std::filesystem::exists(execPath.parent_path().parent_path() / "docs" / "7280.jpg")) {
            projectRoot = execPath.parent_path().parent_path();
        }
    }

    if (outputDir.is_relative() && ! std::filesystem::exists(outputDir)) {
        outputDir = projectRoot / outputDir;
    }
    if (! gtDirPath.empty() && gtDirPath.is_relative() && ! std::filesystem::exists(gtDirPath)) {
        if (std::filesystem::exists(projectRoot / gtDirPath)) {
            gtDirPath = projectRoot / gtDirPath;
        }
    } else if (gtDirPath.empty() && std::filesystem::exists(projectRoot / "docs" / "ground_truth")) {
        // Habilita automaticamente o diretorio de ground-truth se disponivel para as imagens correspondentes
        gtDirPath = projectRoot / "docs" / "ground_truth";
    }
    if (! singleGtMaskPath.empty() && singleGtMaskPath.is_relative() && ! std::filesystem::exists(singleGtMaskPath)) {
        if (std::filesystem::exists(projectRoot / singleGtMaskPath)) {
            singleGtMaskPath = projectRoot / singleGtMaskPath;
        }
    }

    if (! saveModelPath.empty() && saveModelPath.is_relative() && ! std::filesystem::exists(saveModelPath.parent_path())) {
        saveModelPath = projectRoot / saveModelPath;
    }
    if (! loadModelPath.empty() && loadModelPath.is_relative() && ! std::filesystem::exists(loadModelPath)) {
        if (std::filesystem::exists(projectRoot / loadModelPath)) {
            loadModelPath = projectRoot / loadModelPath;
        }
    }

    melanoma::core::LesionClassifier loadedModel;
    bool hasLoadedModel = false;
    if (! loadModelPath.empty()) {
        if (loadedModel.loadModel(loadModelPath)) {
            hasLoadedModel = true;
        } else {
            std::cerr << "[ERRO] Nao foi possivel carregar o modelo em: " << loadModelPath.string() << "\n";
            return 1;
        }
    }

    if (csvPath.empty()) {
        csvPath = outputDir / "metrics.csv";
    }

    std::cout << "===============================================================================\n"
              << " Melanoma PDI — Segmentacao e Caracterizacao Morfologica/Cromatica ABCD (CLI)\n"
              << " Escopo: Analise Quantitativa de Imagens Dermatoscopicas (Estritamente Nao Clinico)\n"
              << "===============================================================================\n"
              << "OpenCV Version    : " << CV_VERSION << "\n"
              << "Project Root      : " << projectRoot.string() << "\n"
              << "Output Directory  : " << outputDir.string() << "\n"
              << "Ground-Truth Dir  : " << (gtDirPath.empty() ? "N/A" : gtDirPath.string()) << "\n"
              << "Loaded Model      : " << (hasLoadedModel ? loadModelPath.string() : "Padrao (ABCD Limiar 4.75)") << "\n"
              << "Metrics CSV       : " << csvPath.string() << "\n"
              << "Segment Channel   : "
              << (segOptions.channel == melanoma::core::SegmentationChannel::LabL ? "CIE L*a*b* (Melanin Enhanced)" : "Grayscale (Inverted)") << "\n"
              << "Segment Method    : "
              << (segOptions.method == melanoma::core::SegmentationMethod::GrabCut ? "Otsu + GrabCut" : "Otsu") << "\n"
              << "Hair Inpainting   : " << (hairOptions.enabled ? "Ativado (2-Stage DullRazor + Telea)" : "Desativado") << "\n"
              << "Bilateral Filter  : " << (hairOptions.applyBilateral ? "Ativado" : "Desativado") << "\n"
              << "Vignette Filter   : " << (segOptions.suppressVignette ? "Ativado (FoV + Clamped Flat-Field)" : "Desativado") << "\n"
              << "-------------------------------------------------------------------------------\n";

    if (evaluateClassifierMode && singleImagePath.empty() && inputDirPath.empty()) {
        runClassifierEvaluation(datasetPath, samplesPerClass, outputDir, saveModelPath);
        return 0;
    }

    std::vector<ImageItem> imagesToProcess;

    if (! singleImagePath.empty()) {
        std::filesystem::path resolvedSingle = singleImagePath;
        if (! std::filesystem::exists(resolvedSingle) && std::filesystem::exists(projectRoot / singleImagePath)) {
            resolvedSingle = projectRoot / singleImagePath;
        }
        if (! std::filesystem::exists(resolvedSingle)) {
            std::cerr << "[ERRO] Arquivo de imagem nao encontrado: " << singleImagePath.string() << "\n";
            return 1;
        }
        ImageItem item;
        item.path = resolvedSingle;
        item.id = resolvedSingle.stem().string();
        item.split = melanoma::io::DatasetSplit::Test;
        item.label = inferClassFromId(item.id);
        imagesToProcess.push_back(item);
    } else if (! inputDirPath.empty()) {
        std::filesystem::path resolvedDir = inputDirPath;
        if (! std::filesystem::exists(resolvedDir) && std::filesystem::exists(projectRoot / inputDirPath)) {
            resolvedDir = projectRoot / inputDirPath;
        }
        if (! std::filesystem::exists(resolvedDir) || ! std::filesystem::is_directory(resolvedDir)) {
            std::cerr << "[ERRO] Diretorio de entrada invalido: " << inputDirPath.string() << "\n";
            return 1;
        }
        for (const auto& entry : std::filesystem::directory_iterator(resolvedDir)) {
            if (entry.is_regular_file()) {
                const auto ext = entry.path().extension().string();
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
                    ImageItem item;
                    item.path = entry.path();
                    item.id = entry.path().stem().string();
                    item.split = melanoma::io::DatasetSplit::Test;
                    item.label = inferClassFromId(item.id);
                    imagesToProcess.push_back(item);
                }
            }
        }
        std::sort(imagesToProcess.begin(), imagesToProcess.end(),
                  [](const ImageItem& a, const ImageItem& b) { return a.id < b.id; });
    } else {
        const auto report = melanoma::io::DatasetManager::inspectDataset(datasetPath);
        if (report.isValid()) {
            std::cout << "Dataset completo encontrado com " << report.totalCount() << " imagens.\n"
                      << "Carregando " << samplesPerClass << " amostras por classe...\n";
            const auto samples = melanoma::io::DatasetManager::listImages(datasetPath, std::nullopt, samplesPerClass);
            for (const auto& s : samples) {
                ImageItem item;
                item.path = s.filePath;
                item.id = s.id;
                item.split = s.split;
                item.label = s.label;
                imagesToProcess.push_back(item);
            }
        } else {
            std::cout << "[INFO] Dataset completo ausente em '" << datasetPath.string() << "'.\n"
                      << "       Carregando imagens de benchmark em 'docs/benchmark/' e 'docs/'...\n";
            const std::filesystem::path benchDir = projectRoot / "docs" / "benchmark";
            if (std::filesystem::exists(benchDir) && std::filesystem::is_directory(benchDir)) {
                for (const auto& entry : std::filesystem::directory_iterator(benchDir)) {
                    if (entry.is_regular_file() && entry.path().extension() == ".jpg") {
                        ImageItem item;
                        item.path = entry.path();
                        item.id = entry.path().stem().string();
                        item.split = melanoma::io::DatasetSplit::Test;
                        item.label = inferClassFromId(item.id);
                        imagesToProcess.push_back(item);
                    }
                }
                std::sort(imagesToProcess.begin(), imagesToProcess.end(),
                          [](const ImageItem& a, const ImageItem& b) { return a.id < b.id; });
            } else {
                std::vector<std::filesystem::path> demoCandidates = {
                    projectRoot / "docs" / "7280.jpg",
                    projectRoot / "docs" / "6068.jpg"
                };
                for (const auto& candidate : demoCandidates) {
                    if (std::filesystem::exists(candidate)) {
                        ImageItem item;
                        item.path = candidate;
                        item.id = candidate.stem().string();
                        item.split = melanoma::io::DatasetSplit::Test;
                        item.label = inferClassFromId(item.id);
                        imagesToProcess.push_back(item);
                    }
                }
            }

            if (imagesToProcess.empty()) {
                std::cerr << "\n[ERRO] Nenhuma imagem encontrada para processamento.\n";
                return 1;
            }
        }
    }

    std::error_code ec;
    std::filesystem::create_directories(outputDir, ec);
    if (ec) {
        std::cerr << "[ERRO] Nao foi possivel criar diretorio de saida: " << outputDir.string() << "\n";
        return 1;
    }

    initCsvFile(csvPath);

    std::cout << "Processando " << imagesToProcess.size() << " imagens...\n";
    std::cout << "-----------------------------------------------------------------------------------------------------------------------------------------\n";
    std::cout << std::left
              << std::setw(15) << "ID"
              << std::setw(10) << "Rotulo"
              << std::setw(8)  << "Area"
              << std::setw(8)  << "Perim"
              << std::setw(7)  << "Comp"
              << std::setw(7)  << "Circ"
              << std::setw(7)  << "Asym"
              << std::setw(7)  << "ABCD"
              << std::setw(11) << "Predito"
              << std::setw(11) << "Axes"
              << std::setw(8)  << "GT_IoU"
              << std::setw(8)  << "GT_Dice"
              << "Status\n";
    std::cout << "-----------------------------------------------------------------------------------------------------------------------------------------\n";

    std::size_t successCount = 0;
    std::size_t gtEvalCount = 0;
    double sumIou = 0.0;
    double sumDice = 0.0;
    double sumPrec = 0.0;
    double sumRec = 0.0;
    double sumAreaErr = 0.0;

    for (const auto& item : imagesToProcess) {
        cv::Mat bgr = cv::imread(item.path.string(), cv::IMREAD_COLOR);
        if (bgr.empty()) {
            std::cerr << std::left << std::setw(15) << item.id
                      << " [FALHA DE LEITURA] " << item.path.string() << "\n";
            continue;
        }

        const auto result = melanoma::core::ImageProcessor::processPipeline(
            bgr, item.id, item.split, item.label, hairOptions, segOptions);

        if (result.success) {
            ++successCount;
        }

        const double abcdThresh = hasLoadedModel ? loadedModel.calibratedAbcdThreshold() : 4.75;
        const auto abcdScore = melanoma::core::LesionClassifier::computeAbcdScore(
            result.features, result.colorFeatures, abcdThresh);

        const melanoma::core::BlindFeatureSample blindSample{result.features, result.colorFeatures};
        const auto predictedPattern = hasLoadedModel
                                          ? loadedModel.predictSvmBlind(blindSample)
                                          : abcdScore.predictedPattern;

        melanoma::core::SegmentationComparisonMetrics gtMetrics;
        const auto gtPath = findGroundTruthMaskPath(item.id, singleGtMaskPath, gtDirPath);
        cv::Mat gtMask;
        if (! gtPath.empty()) {
            gtMask = cv::imread(gtPath.string(), cv::IMREAD_GRAYSCALE);
            if (! gtMask.empty()) {
                gtMetrics = melanoma::core::ImageProcessor::compareMasks(result.artifacts.finalMask, gtMask);
                if (gtMetrics.valid) {
                    ++gtEvalCount;
                    sumIou += gtMetrics.iou;
                    sumDice += gtMetrics.dice;
                    sumPrec += gtMetrics.precision;
                    sumRec += gtMetrics.recall;
                    sumAreaErr += gtMetrics.relativeAreaError;
                }
            }
        }

        // Salva artefatos intermediarios e finais
        const std::string prefix = (outputDir / item.id).string();
        cv::imwrite(prefix + "_1_hair_mask.png", result.artifacts.hairMask);
        cv::imwrite(prefix + "_2_inpainted.png", result.artifacts.inpainted);
        cv::imwrite(prefix + "_3_channel.png", result.artifacts.segmentationChannel);
        cv::imwrite(prefix + "_4_raw_otsu.png", result.artifacts.rawOtsuMask);
        cv::imwrite(prefix + "_5_final_mask.png", result.artifacts.finalMask);
        cv::imwrite(prefix + "_6_contour_overlay.png", result.artifacts.contourOverlay);

        if (gtMetrics.valid) {
            const cv::Mat gtOverlay = melanoma::core::ImageProcessor::createGroundTruthComparisonOverlay(
                result.artifacts.inpainted, result.artifacts.finalMask, gtMask);
            cv::imwrite(prefix + "_7_gt_comparison.png", gtOverlay);
        }

        appendMetricsToCsv(csvPath, item, result, abcdScore, predictedPattern, gtMetrics);

        const auto& f = result.features;
        std::ostringstream axesStr;
        axesStr << std::fixed << std::setprecision(0) << f.majorAxisPx << "/" << f.minorAxisPx;

        std::ostringstream iouStr, diceStr;
        if (gtMetrics.valid) {
            iouStr << std::fixed << std::setprecision(3) << gtMetrics.iou;
            diceStr << std::fixed << std::setprecision(3) << gtMetrics.dice;
        } else {
            iouStr << "-";
            diceStr << "-";
        }

        std::cout << std::left << std::fixed
                  << std::setw(15) << item.id
                  << std::setw(10) << melanoma::io::DatasetManager::toString(item.label)
                  << std::setw(8)  << std::setprecision(0) << f.area
                  << std::setw(8)  << std::setprecision(1) << f.perimeter
                  << std::setw(7)  << std::setprecision(2) << f.compactness
                  << std::setw(7)  << std::setprecision(2) << f.circularity
                  << std::setw(7)  << std::setprecision(2) << f.asymmetryIndex
                  << std::setw(7)  << std::setprecision(2) << abcdScore.totalScore
                  << std::setw(11) << melanoma::io::DatasetManager::toString(predictedPattern)
                  << std::setw(11) << axesStr.str()
                  << std::setw(8)  << iouStr.str()
                  << std::setw(8)  << diceStr.str()
                  << (result.success ? "[OK]" : "[AVISO]") << "\n";
    }

    std::cout << "-----------------------------------------------------------------------------------------------------------------------------------------\n";
    std::cout << "Processamento concluido: " << successCount << "/" << imagesToProcess.size()
              << " imagens segmentadas com sucesso.\n";

    if (gtEvalCount > 0) {
        const double invN = 1.0 / static_cast<double>(gtEvalCount);
        std::cout << std::fixed << std::setprecision(4)
                  << "Avaliacao Quantitativa contra Mascaras de Referencia Independentes (N = " << gtEvalCount << "):\n"
                  << "  -> Mean IoU (Jaccard) : " << (sumIou * invN) << "\n"
                  << "  -> Mean Dice          : " << (sumDice * invN) << "\n"
                  << "  -> Mean Precision     : " << (sumPrec * invN) << "\n"
                  << "  -> Mean Recall        : " << (sumRec * invN) << "\n"
                  << "  -> Mean Area Error    : " << (sumAreaErr * invN * 100.0) << "%\n";
    }

    std::cout << "Artefatos visuais e metricas salvos em:\n"
              << "  -> Imagens intermediarias : " << outputDir.string() << "\n"
              << "  -> Relatorio de metricas  : " << csvPath.string() << "\n"
              << "===============================================================================\n";

    if (evaluateClassifierMode) {
        runClassifierEvaluation(datasetPath, samplesPerClass, outputDir, saveModelPath);
    }

    return 0;
}
