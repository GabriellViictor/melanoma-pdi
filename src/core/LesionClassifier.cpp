#include "core/LesionClassifier.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace melanoma::core {

AbcdCharacterizationScore LesionClassifier::computeAbcdScore(const MorphologicalFeatures& morph,
                                                             const ColorFeatures& color,
                                                             double threshold) {
    AbcdCharacterizationScore score;
    if (! morph.valid) {
        return score;
    }

    // A — Subescore de Assimetria Biaxial em [0.0, 2.0]:
    const double aMaj = std::clamp((morph.asymmetryMajor - 0.06) / 0.22, 0.0, 1.0);
    const double aMin = std::clamp((morph.asymmetryMinor - 0.06) / 0.22, 0.0, 1.0);
    score.asymmetrySubscore = aMaj + aMin;

    // B — Subescore de Irregularidade de Borda em [0.0, 8.0]:
    const double compExcess = std::clamp((morph.compactness - 1.25) / 2.25, 0.0, 1.0);
    const double solidityDeficit = std::clamp((0.95 - morph.solidity) / 0.25, 0.0, 1.0);
    const double radialIrreg = std::clamp((morph.borderRadialVariance - 0.015) / 0.12, 0.0, 1.0);
    score.borderSubscore = 8.0 * (0.45 * compExcess + 0.30 * solidityDeficit + 0.25 * radialIrreg);

    // C — Subescore de Heterogeneidade Cromática em [1.0, 6.0]:
    const double clusterTerm = static_cast<double>(std::clamp(color.colorClusters, 1, 6));
    const double chromaSpread = std::clamp((color.lesionStdL + 1.5 * color.lesionStdA + 1.5 * color.lesionStdBStar - 18.0) / 25.0,
                                           0.0, 2.0);
    score.colorSubscore = std::clamp(clusterTerm + chromaSpread, 1.0, 6.0);

    // D — Subescore de Extensão Geométrica em [1.0, 5.0]:
    score.diameterSubscore = std::clamp(morph.majorAxisPx / 28.0, 1.0, 5.0);

    // Combinação linear clássica (pesos da regra ABCD: 1.3*A + 0.1*B + 0.5*C + 0.5*D)
    score.totalScore = 1.3 * score.asymmetrySubscore +
                       0.1 * score.borderSubscore +
                       0.5 * score.colorSubscore +
                       0.5 * score.diameterSubscore;

    score.predictedPattern = (score.totalScore >= threshold)
                                 ? io::LesionClass::Malignant
                                 : io::LesionClass::Benign;

    return score;
}

double LesionClassifier::calibrateAbcdThreshold(const std::vector<ClassifierSample>& validationSamples) {
    // Busca o limiar ótimo na grade [2.50, 7.00] maximizando acurácia balanceada + F1
    // ESTRITAMENTE sobre a partição de validação (nunca sobre o teste cego!).
    double bestThreshold = 4.75;
    double bestObjective = -1.0;

    for (double t = 2.50; t <= 7.00 + 1e-6; t += 0.05) {
        const auto m = evaluateAbcdBaseline(validationSamples, t);
        if (m.totalEvaluated == 0) {
            continue;
        }
        const double balancedAcc = 0.5 * (m.sensitivity + m.specificity);
        const double objective = 0.70 * balancedAcc + 0.30 * m.f1Score;
        if (objective > bestObjective) {
            bestObjective = objective;
            bestThreshold = t;
        }
    }
    return bestThreshold;
}

std::array<float, LesionClassifier::kFeatureDimension> LesionClassifier::toFeatureVector(
    const MorphologicalFeatures& morph,
    const ColorFeatures& color) {
    const auto score = computeAbcdScore(morph, color);
    return {
        static_cast<float>(score.asymmetrySubscore),
        static_cast<float>(score.borderSubscore),
        static_cast<float>(score.colorSubscore),
        static_cast<float>(score.diameterSubscore),
        static_cast<float>(score.totalScore),
        static_cast<float>(morph.compactness),
        static_cast<float>(morph.circularity),
        static_cast<float>(morph.solidity),
        static_cast<float>(morph.borderRadialVariance),
        static_cast<float>(morph.equivalentDiameter),
        static_cast<float>(morph.majorAxisPx),
        static_cast<float>(morph.minorAxisPx),
        static_cast<float>(morph.asymmetryMajor),
        static_cast<float>(morph.asymmetryMinor),
        static_cast<float>(morph.asymmetryIndex),
        static_cast<float>(color.colorClusters),
        static_cast<float>(color.lesionMeanL),
        static_cast<float>(color.lesionStdL),
        static_cast<float>(color.lesionMeanA),
        static_cast<float>(color.lesionStdA)
    };
}

std::array<float, LesionClassifier::kFeatureDimension> LesionClassifier::standardize(
    const std::array<float, kFeatureDimension>& raw) const {
    std::array<float, kFeatureDimension> out{};
    for (std::size_t j = 0; j < kFeatureDimension; ++j) {
        out[j] = (raw[j] - mean_[j]) / stdDev_[j];
    }
    return out;
}

bool LesionClassifier::trainSvm(const std::vector<ClassifierSample>& trainSamples,
                                const std::vector<ClassifierSample>& validationSamples,
                                double cParam) {
    std::vector<std::array<float, kFeatureDimension>> validFeatures;
    std::vector<int> labels;
    validFeatures.reserve(trainSamples.size());
    labels.reserve(trainSamples.size());

    for (const auto& s : trainSamples) {
        if (! s.morph.valid) {
            continue;
        }
        validFeatures.push_back(toFeatureVector(s.morph, s.color));
        labels.push_back(s.groundTruthLabel == io::LesionClass::Malignant ? 1 : -1);
    }

    if (validFeatures.size() < 4) {
        trained_ = false;
        return false;
    }

    // 1. Calcula média e desvio-padrão (Z-score) ESTRITAMENTE sobre a partição de TREINO
    mean_.fill(0.0f);
    stdDev_.fill(0.0f);
    const float n = static_cast<float>(validFeatures.size());

    for (const auto& vec : validFeatures) {
        for (std::size_t j = 0; j < kFeatureDimension; ++j) {
            mean_[j] += vec[j] / n;
        }
    }

    for (const auto& vec : validFeatures) {
        for (std::size_t j = 0; j < kFeatureDimension; ++j) {
            const float diff = vec[j] - mean_[j];
            stdDev_[j] += (diff * diff) / n;
        }
    }

    for (std::size_t j = 0; j < kFeatureDimension; ++j) {
        stdDev_[j] = std::sqrt(stdDev_[j]);
        if (stdDev_[j] < 1e-5f) {
            stdDev_[j] = 1.0f;
        }
    }

    // 2. Monta matriz padronizada de treino e calcula os Vetores Protótipos Médios
    //    para o Classificador de Distância Mínima (Gonzalez & Woods, Cap. 12)
    cv::Mat trainMat(static_cast<int>(validFeatures.size()), static_cast<int>(kFeatureDimension), CV_32F);
    cv::Mat labelMat(static_cast<int>(labels.size()), 1, CV_32S);
    benignPrototype_.fill(0.0f);
    malignantPrototype_.fill(0.0f);
    int benCount = 0;
    int malCount = 0;

    for (std::size_t i = 0; i < validFeatures.size(); ++i) {
        const auto zVec = standardize(validFeatures[i]);
        for (std::size_t j = 0; j < kFeatureDimension; ++j) {
            trainMat.at<float>(static_cast<int>(i), static_cast<int>(j)) = zVec[j];
            if (labels[i] > 0) {
                malignantPrototype_[j] += zVec[j];
            } else {
                benignPrototype_[j] += zVec[j];
            }
        }
        if (labels[i] > 0) ++malCount;
        else ++benCount;
        labelMat.at<int>(static_cast<int>(i), 0) = labels[i];
    }

    if (benCount > 0) {
        for (float& v : benignPrototype_) v /= static_cast<float>(benCount);
    }
    if (malCount > 0) {
        for (float& v : malignantPrototype_) v /= static_cast<float>(malCount);
    }

    // 3. Calibração de hiperparâmetros na partição de VALIDAÇÃO (quando fornecida)
    const auto& calibrationSet = validationSamples.empty() ? trainSamples : validationSamples;
    calibratedAbcdThreshold_ = calibrateAbcdThreshold(calibrationSet);

    cv::Ptr<cv::ml::TrainData> trainData = cv::ml::TrainData::create(trainMat, cv::ml::ROW_SAMPLE, labelMat);

    if (! validationSamples.empty()) {
        // Seleciona o melhor parâmetro de regularização C da SVM Linear estritamente na VALIDAÇÃO
        const std::vector<double> candidateCs = {0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5};
        double bestValObj = -1.0;
        double bestC = cParam;
        cv::Ptr<cv::ml::SVM> bestSvm;

        for (const double c : candidateCs) {
            auto candidate = cv::ml::SVM::create();
            candidate->setType(cv::ml::SVM::C_SVC);
            candidate->setKernel(cv::ml::SVM::LINEAR);
            candidate->setC(c);
            candidate->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 2000, 1e-6));
            if (! candidate->train(trainData)) {
                continue;
            }
            svm_ = candidate;
            trained_ = true;
            const auto valM = evaluateSvm(validationSamples);
            const double valObj = 0.60 * valM.accuracy + 0.40 * valM.f1Score;
            if (valObj > bestValObj) {
                bestValObj = valObj;
                bestC = c;
                bestSvm = candidate;
            }
        }
        selectedSvmC_ = bestC;
        svm_ = bestSvm;
        trained_ = (! svm_.empty());
    } else {
        selectedSvmC_ = cParam;
        svm_ = cv::ml::SVM::create();
        svm_->setType(cv::ml::SVM::C_SVC);
        svm_->setKernel(cv::ml::SVM::LINEAR);
        svm_->setC(cParam);
        svm_->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 2000, 1e-6));
        trained_ = svm_->train(trainData);
    }

    return trained_;
}

bool LesionClassifier::saveModel(const std::filesystem::path& modelPath) const {
    if (! trained_ || svm_.empty()) {
        return false;
    }

    std::error_code ec;
    if (modelPath.has_parent_path()) {
        std::filesystem::create_directories(modelPath.parent_path(), ec);
    }

    // Salva a SVM do OpenCV em arquivo auxiliar e os parâmetros completos (Z-score, protótipos e limiar) no .yml
    const std::filesystem::path svmPath = modelPath.parent_path() / (modelPath.stem().string() + "_svm.yml");
    svm_->save(svmPath.string());

    cv::FileStorage fs(modelPath.string(), cv::FileStorage::WRITE);
    if (! fs.isOpened()) {
        return false;
    }

    cv::Mat meanMat(1, static_cast<int>(kFeatureDimension), CV_32F, const_cast<float*>(mean_.data()));
    cv::Mat stdMat(1, static_cast<int>(kFeatureDimension), CV_32F, const_cast<float*>(stdDev_.data()));
    cv::Mat benProtoMat(1, static_cast<int>(kFeatureDimension), CV_32F, const_cast<float*>(benignPrototype_.data()));
    cv::Mat malProtoMat(1, static_cast<int>(kFeatureDimension), CV_32F, const_cast<float*>(malignantPrototype_.data()));

    fs << "calibrated_abcd_threshold" << calibratedAbcdThreshold_;
    fs << "selected_svm_c" << selectedSvmC_;
    fs << "svm_model_filename" << svmPath.filename().string();
    fs << "zscore_mean" << meanMat;
    fs << "zscore_std" << stdMat;
    fs << "prototype_benign" << benProtoMat;
    fs << "prototype_malignant" << malProtoMat;
    fs.release();

    return true;
}

bool LesionClassifier::loadModel(const std::filesystem::path& modelPath) {
    if (! std::filesystem::exists(modelPath)) {
        return false;
    }

    cv::FileStorage fs(modelPath.string(), cv::FileStorage::READ);
    if (! fs.isOpened()) {
        return false;
    }

    std::string svmFilename;
    cv::Mat meanMat, stdMat, benProtoMat, malProtoMat;
    fs["calibrated_abcd_threshold"] >> calibratedAbcdThreshold_;
    fs["selected_svm_c"] >> selectedSvmC_;
    fs["svm_model_filename"] >> svmFilename;
    fs["zscore_mean"] >> meanMat;
    fs["zscore_std"] >> stdMat;
    fs["prototype_benign"] >> benProtoMat;
    fs["prototype_malignant"] >> malProtoMat;
    fs.release();

    if (meanMat.cols != static_cast<int>(kFeatureDimension) ||
        stdMat.cols != static_cast<int>(kFeatureDimension) ||
        benProtoMat.cols != static_cast<int>(kFeatureDimension) ||
        malProtoMat.cols != static_cast<int>(kFeatureDimension)) {
        return false;
    }

    for (std::size_t j = 0; j < kFeatureDimension; ++j) {
        mean_[j] = meanMat.at<float>(0, static_cast<int>(j));
        stdDev_[j] = stdMat.at<float>(0, static_cast<int>(j));
        benignPrototype_[j] = benProtoMat.at<float>(0, static_cast<int>(j));
        malignantPrototype_[j] = malProtoMat.at<float>(0, static_cast<int>(j));
    }

    const std::filesystem::path svmPath = modelPath.parent_path() / svmFilename;
    if (! std::filesystem::exists(svmPath)) {
        return false;
    }

    svm_ = cv::ml::SVM::load(svmPath.string());
    trained_ = (! svm_.empty());
    return trained_;
}

io::LesionClass LesionClassifier::predictAbcdBlind(const BlindFeatureSample& sample, double threshold) {
    return computeAbcdScore(sample.morph, sample.color, threshold).predictedPattern;
}

io::LesionClass LesionClassifier::predictMinDistBlind(const BlindFeatureSample& sample) const {
    if (! trained_ || ! sample.morph.valid) {
        return computeAbcdScore(sample.morph, sample.color, calibratedAbcdThreshold_).predictedPattern;
    }

    const auto zVec = standardize(toFeatureVector(sample.morph, sample.color));
    double distBenSq = 0.0;
    double distMalSq = 0.0;
    for (std::size_t j = 0; j < kFeatureDimension; ++j) {
        const double db = static_cast<double>(zVec[j] - benignPrototype_[j]);
        const double dm = static_cast<double>(zVec[j] - malignantPrototype_[j]);
        distBenSq += db * db;
        distMalSq += dm * dm;
    }
    return (distMalSq < distBenSq) ? io::LesionClass::Malignant : io::LesionClass::Benign;
}

io::LesionClass LesionClassifier::predictSvmBlind(const BlindFeatureSample& sample) const {
    return predictSvm(sample.morph, sample.color);
}

io::LesionClass LesionClassifier::predictSvm(const MorphologicalFeatures& morph,
                                             const ColorFeatures& color) const {
    if (! trained_ || svm_.empty() || ! morph.valid) {
        return computeAbcdScore(morph, color, calibratedAbcdThreshold_).predictedPattern;
    }

    const auto zVec = standardize(toFeatureVector(morph, color));
    cv::Mat sampleMat(1, static_cast<int>(kFeatureDimension), CV_32F);
    for (std::size_t j = 0; j < kFeatureDimension; ++j) {
        sampleMat.at<float>(0, static_cast<int>(j)) = zVec[j];
    }

    const float response = svm_->predict(sampleMat);
    return (response > 0.0f) ? io::LesionClass::Malignant : io::LesionClass::Benign;
}

std::vector<io::LesionClass> LesionClassifier::predictAbcdBatchBlind(
    const std::vector<BlindFeatureSample>& blindSamples,
    double threshold) {
    std::vector<io::LesionClass> preds;
    preds.reserve(blindSamples.size());
    for (const auto& s : blindSamples) {
        preds.push_back(predictAbcdBlind(s, threshold));
    }
    return preds;
}

std::vector<io::LesionClass> LesionClassifier::predictMinDistBatchBlind(
    const std::vector<BlindFeatureSample>& blindSamples) const {
    std::vector<io::LesionClass> preds;
    preds.reserve(blindSamples.size());
    for (const auto& s : blindSamples) {
        preds.push_back(predictMinDistBlind(s));
    }
    return preds;
}

std::vector<io::LesionClass> LesionClassifier::predictSvmBatchBlind(
    const std::vector<BlindFeatureSample>& blindSamples) const {
    std::vector<io::LesionClass> preds;
    preds.reserve(blindSamples.size());
    for (const auto& s : blindSamples) {
        preds.push_back(predictSvmBlind(s));
    }
    return preds;
}

ClassificationMetrics LesionClassifier::finalizeMetrics(int tp, int tn, int fp, int fn) {
    ClassificationMetrics m;
    m.truePositives = tp;
    m.trueNegatives = tn;
    m.falsePositives = fp;
    m.falseNegatives = fn;

    const int total = tp + tn + fp + fn;
    m.totalEvaluated = total;
    m.accuracy = (total > 0) ? static_cast<double>(tp + tn) / static_cast<double>(total) : 0.0;
    m.sensitivity = (tp + fn > 0) ? static_cast<double>(tp) / static_cast<double>(tp + fn) : 0.0;
    m.specificity = (tn + fp > 0) ? static_cast<double>(tn) / static_cast<double>(tn + fp) : 0.0;
    m.precision = (tp + fp > 0) ? static_cast<double>(tp) / static_cast<double>(tp + fp) : 0.0;
    m.f1Score = (m.precision + m.sensitivity > 0.0)
                    ? (2.0 * m.precision * m.sensitivity) / (m.precision + m.sensitivity)
                    : 0.0;
    return m;
}

ClassificationMetrics LesionClassifier::computeMetricsFromPredictions(
    const std::vector<io::LesionClass>& predictions,
    const std::vector<io::LesionClass>& groundTruthLabels,
    const std::vector<bool>& validMask) {
    const std::size_t n = std::min(predictions.size(), groundTruthLabels.size());
    int tp = 0, tn = 0, fp = 0, fn = 0;

    for (std::size_t i = 0; i < n; ++i) {
        if (! validMask.empty() && i < validMask.size() && ! validMask[i]) {
            continue;
        }
        const auto pred = predictions[i];
        const auto truth = groundTruthLabels[i];
        if (truth == io::LesionClass::Malignant) {
            if (pred == io::LesionClass::Malignant) ++tp;
            else ++fn;
        } else {
            if (pred == io::LesionClass::Benign) ++tn;
            else ++fp;
        }
    }
    return finalizeMetrics(tp, tn, fp, fn);
}

ClassificationMetrics LesionClassifier::evaluateAbcdBaseline(const std::vector<ClassifierSample>& samples,
                                                             double threshold) {
    std::vector<BlindFeatureSample> blind;
    std::vector<io::LesionClass> truths;
    std::vector<bool> valids;
    blind.reserve(samples.size());
    truths.reserve(samples.size());
    valids.reserve(samples.size());

    for (const auto& s : samples) {
        blind.push_back({s.morph, s.color});
        truths.push_back(s.groundTruthLabel);
        valids.push_back(s.morph.valid);
    }

    const auto preds = predictAbcdBatchBlind(blind, threshold);
    return computeMetricsFromPredictions(preds, truths, valids);
}

ClassificationMetrics LesionClassifier::evaluateMinDist(const std::vector<ClassifierSample>& samples) const {
    std::vector<BlindFeatureSample> blind;
    std::vector<io::LesionClass> truths;
    std::vector<bool> valids;
    blind.reserve(samples.size());
    truths.reserve(samples.size());
    valids.reserve(samples.size());

    for (const auto& s : samples) {
        blind.push_back({s.morph, s.color});
        truths.push_back(s.groundTruthLabel);
        valids.push_back(s.morph.valid);
    }

    const auto preds = predictMinDistBatchBlind(blind);
    return computeMetricsFromPredictions(preds, truths, valids);
}

ClassificationMetrics LesionClassifier::evaluateSvm(const std::vector<ClassifierSample>& samples) const {
    std::vector<BlindFeatureSample> blind;
    std::vector<io::LesionClass> truths;
    std::vector<bool> valids;
    blind.reserve(samples.size());
    truths.reserve(samples.size());
    valids.reserve(samples.size());

    for (const auto& s : samples) {
        blind.push_back({s.morph, s.color});
        truths.push_back(s.groundTruthLabel);
        valids.push_back(s.morph.valid);
    }

    const auto preds = predictSvmBatchBlind(blind);
    return computeMetricsFromPredictions(preds, truths, valids);
}

std::uint64_t LesionClassifier::computeImageHash(const cv::Mat& image) {
    if (image.empty()) {
        return 0;
    }
    // Hash FNV-1a 64-bit sobre os bytes brutos da matriz de pixels
    std::uint64_t hash = 14695981039346656037ULL;
    const std::size_t rowBytes = static_cast<std::size_t>(image.cols) * image.elemSize();
    for (int y = 0; y < image.rows; ++y) {
        const uchar* ptr = image.ptr<uchar>(y);
        for (std::size_t i = 0; i < rowBytes; ++i) {
            hash ^= static_cast<std::uint64_t>(ptr[i]);
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

SplitIntegrityReport LesionClassifier::verifyThreeWayDisjointness(
    const std::vector<io::ImageEntry>& trainEntries,
    const std::vector<std::uint64_t>& trainHashes,
    const std::vector<io::ImageEntry>& valEntries,
    const std::vector<std::uint64_t>& valHashes,
    const std::vector<io::ImageEntry>& testEntries,
    const std::vector<std::uint64_t>& testHashes) {
    SplitIntegrityReport report;
    report.trainCount = trainEntries.size();
    report.validationCount = valEntries.size();
    report.testCount = testEntries.size();

    std::unordered_set<std::string> seenPaths;
    std::unordered_set<std::uint64_t> seenHashes;

    auto checkAndInsert = [&](const std::vector<io::ImageEntry>& entries,
                              const std::vector<std::uint64_t>& hashes) {
        std::unordered_set<std::string> localPaths;
        std::unordered_set<std::uint64_t> localHashes;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const std::string canonical = std::filesystem::weakly_canonical(entries[i].filePath).string();
            if (seenPaths.count(canonical) > 0) {
                ++report.overlappingPaths;
            }
            localPaths.insert(canonical);

            if (i < hashes.size() && hashes[i] != 0) {
                if (seenHashes.count(hashes[i]) > 0) {
                    ++report.duplicateImageHashes;
                }
                localHashes.insert(hashes[i]);
            }
        }
        seenPaths.insert(localPaths.begin(), localPaths.end());
        seenHashes.insert(localHashes.begin(), localHashes.end());
    };

    checkAndInsert(trainEntries, trainHashes);
    checkAndInsert(valEntries, valHashes);
    checkAndInsert(testEntries, testHashes);

    report.strictlyDisjoint = (report.overlappingPaths == 0) && (report.duplicateImageHashes == 0);
    return report;
}

} // namespace melanoma::core
