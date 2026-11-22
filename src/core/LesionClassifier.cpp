#include "core/LesionClassifier.hpp"

#include <algorithm>
#include <cmath>

namespace melanoma::core {

AbcdCharacterizationScore LesionClassifier::computeAbcdScore(const MorphologicalFeatures& morph,
                                                             const ColorFeatures& color,
                                                             double threshold) {
    AbcdCharacterizationScore score;
    if (! morph.valid) {
        return score;
    }

    // A — Subescore de Assimetria Biaxial em [0.0, 2.0]:
    // Cada eixo (maior e menor) contribui entre 0 e 1 ponto proporcionalmente à razão de área não sobreposta
    const double aMaj = std::clamp((morph.asymmetryMajor - 0.06) / 0.22, 0.0, 1.0);
    const double aMin = std::clamp((morph.asymmetryMinor - 0.06) / 0.22, 0.0, 1.0);
    score.asymmetrySubscore = aMaj + aMin;

    // B — Subescore de Irregularidade de Borda em [0.0, 8.0]:
    // Combina o excesso de compacidade de Polsby-Popper (C - 1.0), o déficit de solidez (1.0 - S)
    // e a variância radial normalizada do contorno
    const double compExcess = std::clamp((morph.compactness - 1.25) / 2.25, 0.0, 1.0);
    const double solidityDeficit = std::clamp((0.95 - morph.solidity) / 0.25, 0.0, 1.0);
    const double radialIrreg = std::clamp((morph.borderRadialVariance - 0.015) / 0.12, 0.0, 1.0);
    score.borderSubscore = 8.0 * (0.45 * compExcess + 0.30 * solidityDeficit + 0.25 * radialIrreg);

    // C — Subescore de Heterogeneidade Cromática em [1.0, 6.0]:
    // Combina a contagem de grupos cromáticos ABCD com a dispersão interna de luminância e cromaticidade
    const double clusterTerm = static_cast<double>(std::clamp(color.colorClusters, 1, 6));
    const double chromaSpread = std::clamp((color.lesionStdL + 1.5 * color.lesionStdA + 1.5 * color.lesionStdBStar - 18.0) / 25.0,
                                           0.0, 2.0);
    score.colorSubscore = std::clamp(clusterTerm + chromaSpread, 1.0, 6.0);

    // D — Subescore de Extensão Geométrica em [1.0, 5.0]:
    // Baseado no eixo maior da elipse ajustada na malha padronizada de 224x224 pixels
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

bool LesionClassifier::trainSvm(const std::vector<ClassifierSample>& trainSamples, double cParam, double gamma) {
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

    // Calcula média e desvio-padrão (Z-score) ESTRITAMENTE sobre o conjunto de treino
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

    cv::Mat trainMat(static_cast<int>(validFeatures.size()), static_cast<int>(kFeatureDimension), CV_32F);
    cv::Mat labelMat(static_cast<int>(labels.size()), 1, CV_32S);

    for (std::size_t i = 0; i < validFeatures.size(); ++i) {
        for (std::size_t j = 0; j < kFeatureDimension; ++j) {
            trainMat.at<float>(static_cast<int>(i), static_cast<int>(j)) =
                (validFeatures[i][j] - mean_[j]) / stdDev_[j];
        }
        labelMat.at<int>(static_cast<int>(i), 0) = labels[i];
    }

    svm_ = cv::ml::SVM::create();
    svm_->setType(cv::ml::SVM::C_SVC);
    svm_->setKernel(cv::ml::SVM::LINEAR);
    svm_->setC(0.08);
    svm_->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, 2000, 1e-6));

    cv::Ptr<cv::ml::TrainData> trainData = cv::ml::TrainData::create(trainMat, cv::ml::ROW_SAMPLE, labelMat);
    trained_ = svm_->train(trainData);
    return trained_;
}

io::LesionClass LesionClassifier::predictSvm(const MorphologicalFeatures& morph,
                                             const ColorFeatures& color) const {
    if (! trained_ || svm_.empty() || ! morph.valid) {
        return computeAbcdScore(morph, color).predictedPattern;
    }

    const auto rawVec = toFeatureVector(morph, color);
    cv::Mat sampleMat(1, static_cast<int>(kFeatureDimension), CV_32F);
    for (std::size_t j = 0; j < kFeatureDimension; ++j) {
        sampleMat.at<float>(0, static_cast<int>(j)) = (rawVec[j] - mean_[j]) / stdDev_[j];
    }

    const float response = svm_->predict(sampleMat);
    return (response > 0.0f) ? io::LesionClass::Malignant : io::LesionClass::Benign;
}

ClassificationMetrics LesionClassifier::finalizeMetrics(int tp, int tn, int fp, int fn) {
    ClassificationMetrics m;
    m.truePositives = tp;
    m.trueNegatives = tn;
    m.falsePositives = fp;
    m.falseNegatives = fn;

    const int total = tp + tn + fp + fn;
    m.accuracy = (total > 0) ? static_cast<double>(tp + tn) / static_cast<double>(total) : 0.0;
    m.sensitivity = (tp + fn > 0) ? static_cast<double>(tp) / static_cast<double>(tp + fn) : 0.0;
    m.specificity = (tn + fp > 0) ? static_cast<double>(tn) / static_cast<double>(tn + fp) : 0.0;
    m.precision = (tp + fp > 0) ? static_cast<double>(tp) / static_cast<double>(tp + fp) : 0.0;
    m.f1Score = (m.precision + m.sensitivity > 0.0)
                    ? (2.0 * m.precision * m.sensitivity) / (m.precision + m.sensitivity)
                    : 0.0;
    return m;
}

ClassificationMetrics LesionClassifier::evaluateAbcdBaseline(const std::vector<ClassifierSample>& testSamples,
                                                             double threshold) {
    int tp = 0, tn = 0, fp = 0, fn = 0;
    for (const auto& s : testSamples) {
        if (! s.morph.valid) {
            continue;
        }
        const auto pred = computeAbcdScore(s.morph, s.color, threshold).predictedPattern;
        if (s.groundTruthLabel == io::LesionClass::Malignant) {
            if (pred == io::LesionClass::Malignant) ++tp;
            else ++fn;
        } else {
            if (pred == io::LesionClass::Benign) ++tn;
            else ++fp;
        }
    }
    return finalizeMetrics(tp, tn, fp, fn);
}

ClassificationMetrics LesionClassifier::evaluateSvm(const std::vector<ClassifierSample>& testSamples) const {
    int tp = 0, tn = 0, fp = 0, fn = 0;
    for (const auto& s : testSamples) {
        if (! s.morph.valid) {
            continue;
        }
        const auto pred = predictSvm(s.morph, s.color);
        if (s.groundTruthLabel == io::LesionClass::Malignant) {
            if (pred == io::LesionClass::Malignant) ++tp;
            else ++fn;
        } else {
            if (pred == io::LesionClass::Benign) ++tn;
            else ++fp;
        }
    }
    return finalizeMetrics(tp, tn, fp, fn);
}

} // namespace melanoma::core
