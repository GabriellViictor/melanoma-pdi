#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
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
              << "  --evaluate-classifier      Treina classificador de padroes ABCD (SVM vs Baseline) em train/ e avalia em test/\n"
              << "  --csv <path>               Caminho do arquivo CSV de metricas (padrao: <output-dir>/metrics.csv)\n"
              << "  -h, --help                 Exibe esta mensagem de ajuda\n\n"
              << "Exemplos:\n"
              << "  " << progName << " --input-dir docs/benchmark --gt-dir docs/ground_truth --output-dir images/results\n"
              << "  " << progName << " --input-dir docs/benchmark --gt-dir docs/ground_truth --no-inpaint --output-dir images/results_no_inpaint\n"
              << "  " << progName << " --dataset images/input --samples 30 --evaluate-classifier\n";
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

void runClassifierEvaluation(const std::filesystem::path& datasetPath,
                             std::size_t samplesPerClass,
                             const melanoma::core::HairRemovalOptions& hairOptions,
                             const melanoma::core::SegmentationOptions& segOptions) {
    const auto report = melanoma::io::DatasetManager::inspectDataset(datasetPath);
    if (! report.isValid()) {
        std::cerr << "[AVISO] Dataset completo nao disponivel em " << datasetPath.string()
                  << " para avaliacao train/test do classificador.\n";
        return;
    }

    const std::size_t nTrain = std::max<std::size_t>(10, samplesPerClass);
    const std::size_t nTest = std::max<std::size_t>(10, samplesPerClass);

    std::cout << "\n===============================================================================\n"
              << " Avaliacao Supervisionada de Padroes ABCD (Particoes Separadas Train -> Test)\n"
              << " Nota: Classificacao estritamente experimental de padroes de imagem (Nao Clinica)\n"
              << "===============================================================================\n"
              << "Extraindo vetores ABCD de " << (nTrain * 2) << " imagens de TREINO e "
              << (nTest * 2) << " imagens de TESTE...\n";

    const auto trainEntries = melanoma::io::DatasetManager::listImages(
        datasetPath, melanoma::io::DatasetSplit::Train, nTrain);
    const auto testEntries = melanoma::io::DatasetManager::listImages(
        datasetPath, melanoma::io::DatasetSplit::Test, nTest);

    std::vector<melanoma::core::ClassifierSample> trainSamples;
    std::vector<melanoma::core::ClassifierSample> testSamples;
    trainSamples.reserve(trainEntries.size());
    testSamples.reserve(testEntries.size());

    for (const auto& entry : trainEntries) {
        cv::Mat img = melanoma::io::DatasetManager::loadImage(entry);
        if (img.empty()) continue;
        const auto res = melanoma::core::ImageProcessor::processPipeline(
            img, entry.id, entry.split, entry.label, hairOptions, segOptions);
        if (res.success) {
            trainSamples.push_back({entry.id, entry.split, entry.label, res.features, res.colorFeatures});
        }
    }

    for (const auto& entry : testEntries) {
        cv::Mat img = melanoma::io::DatasetManager::loadImage(entry);
        if (img.empty()) continue;
        const auto res = melanoma::core::ImageProcessor::processPipeline(
            img, entry.id, entry.split, entry.label, hairOptions, segOptions);
        if (res.success) {
            testSamples.push_back({entry.id, entry.split, entry.label, res.features, res.colorFeatures});
        }
    }

    melanoma::core::LesionClassifier classifier;
    classifier.trainSvm(trainSamples, 2.5, 0.06);

    const auto baselineMetrics = melanoma::core::LesionClassifier::evaluateAbcdBaseline(testSamples, 4.75);
    const auto svmMetrics = classifier.evaluateSvm(testSamples);

    std::cout << std::fixed << std::setprecision(3)
              << "-------------------------------------------------------------------------------\n"
              << "Metodo Avaliado (Particao TEST)   TP   TN   FP   FN   Acc    Sens   Spec   F1\n"
              << "-------------------------------------------------------------------------------\n"
              << std::left << std::setw(34) << "1. Baseline Linear ABCD (Limiar)"
              << std::setw(5) << baselineMetrics.truePositives
              << std::setw(5) << baselineMetrics.trueNegatives
              << std::setw(5) << baselineMetrics.falsePositives
              << std::setw(5) << baselineMetrics.falseNegatives
              << std::setw(7) << baselineMetrics.accuracy
              << std::setw(7) << baselineMetrics.sensitivity
              << std::setw(7) << baselineMetrics.specificity
              << baselineMetrics.f1Score << "\n"
              << std::left << std::setw(34) << "2. SVM RBF (Z-Score + 20 Feat.)"
              << std::setw(5) << svmMetrics.truePositives
              << std::setw(5) << svmMetrics.trueNegatives
              << std::setw(5) << svmMetrics.falsePositives
              << std::setw(5) << svmMetrics.falseNegatives
              << std::setw(7) << svmMetrics.accuracy
              << std::setw(7) << svmMetrics.sensitivity
              << std::setw(7) << svmMetrics.specificity
              << svmMetrics.f1Score << "\n"
              << "===============================================================================\n";
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path datasetPath = "images/input";
    std::filesystem::path singleImagePath;
    std::filesystem::path inputDirPath;
    std::filesystem::path outputDir = "images/results";
    std::filesystem::path singleGtMaskPath;
    std::filesystem::path gtDirPath;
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
        runClassifierEvaluation(datasetPath, samplesPerClass, hairOptions, segOptions);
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
    std::cout << "---------------------------------------------------------------------------------------------------------------------------------\n";
    std::cout << std::left
              << std::setw(15) << "ID"
              << std::setw(10) << "Rotulo"
              << std::setw(8)  << "Area"
              << std::setw(8)  << "Perim"
              << std::setw(7)  << "Comp"
              << std::setw(7)  << "Circ"
              << std::setw(7)  << "Asym"
              << std::setw(7)  << "ABCD"
              << std::setw(11) << "Axes"
              << std::setw(8)  << "GT_IoU"
              << std::setw(8)  << "GT_Dice"
              << "Status\n";
    std::cout << "---------------------------------------------------------------------------------------------------------------------------------\n";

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

        const auto abcdScore = melanoma::core::LesionClassifier::computeAbcdScore(
            result.features, result.colorFeatures);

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

        appendMetricsToCsv(csvPath, item, result, abcdScore, abcdScore.predictedPattern, gtMetrics);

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
                  << std::setw(11) << axesStr.str()
                  << std::setw(8)  << iouStr.str()
                  << std::setw(8)  << diceStr.str()
                  << (result.success ? "[OK]" : "[AVISO]") << "\n";
    }

    std::cout << "---------------------------------------------------------------------------------------------------------------------------------\n";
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
        runClassifierEvaluation(datasetPath, samplesPerClass, hairOptions, segOptions);
    }

    return 0;
}
