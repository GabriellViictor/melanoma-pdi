#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/ml.hpp>

#include "core/ImageProcessor.hpp"

namespace melanoma::core {

struct AbcdCharacterizationScore {
    double asymmetrySubscore = 0.0;     // Componente A em [0, 2]
    double borderSubscore = 0.0;        // Componente B em [0, 8]
    double colorSubscore = 0.0;         // Componente C em [1, 6]
    double diameterSubscore = 0.0;      // Componente D em [1, 5]
    double totalScore = 0.0;            // Índice composto 1.3*A + 0.1*B + 0.5*C + 0.5*D
    io::LesionClass predictedPattern = io::LesionClass::Benign; // Padrão regular vs. atípico (não clínico)
};

struct ClassificationMetrics {
    int truePositives = 0;              // Malignant classificados como padrão atípico/Malignant
    int trueNegatives = 0;              // Benign classificados como padrão regular/Benign
    int falsePositives = 0;             // Benign classificados como padrão atípico/Malignant
    int falseNegatives = 0;             // Malignant classificados como padrão regular/Benign

    double accuracy = 0.0;              // (TP + TN) / Total
    double sensitivity = 0.0;           // TP / (TP + FN) (Recall para classe Malignant)
    double specificity = 0.0;           // TN / (TN + FP) (Taxa de acerto em Benign)
    double precision = 0.0;             // TP / (TP + FP)
    double f1Score = 0.0;               // 2 * P * R / (P + R)
};

struct ClassifierSample {
    std::string id;
    io::DatasetSplit split = io::DatasetSplit::Train;
    io::LesionClass groundTruthLabel = io::LesionClass::Benign;
    MorphologicalFeatures morph;
    ColorFeatures color;
};

class LesionClassifier {
public:
    static constexpr std::size_t kFeatureDimension = 20;

    // 1. Índice determinístico de complexidade morfológica-cromática ABCD (caráter estritamente não clínico)
    static AbcdCharacterizationScore computeAbcdScore(const MorphologicalFeatures& morph,
                                                      const ColorFeatures& color,
                                                      double threshold = 4.75);

    // 2. Montagem do vetor numérico de 20 atributos ABCD + Hu + Cor para aprendizado supervisionado
    static std::array<float, kFeatureDimension> toFeatureVector(const MorphologicalFeatures& morph,
                                                                const ColorFeatures& color);

    // 3. Treinamento do classificador supervisionado (Z-score + cv::ml::SVM RBF) exclusivamente em dados de treino
    bool trainSvm(const std::vector<ClassifierSample>& trainSamples, double cParam = 2.0, double gamma = 0.08);

    // 4. Predição de padrão (Benign vs. Malignant) com o modelo SVM treinado
    io::LesionClass predictSvm(const MorphologicalFeatures& morph, const ColorFeatures& color) const;

    // 5. Avaliação quantitativa (Matriz de Confusão, Sensibilidade, Especificidade, F1) em conjunto de teste separado
    static ClassificationMetrics evaluateAbcdBaseline(const std::vector<ClassifierSample>& testSamples,
                                                      double threshold = 4.75);
    ClassificationMetrics evaluateSvm(const std::vector<ClassifierSample>& testSamples) const;

    bool isTrained() const { return trained_; }

private:
    static ClassificationMetrics finalizeMetrics(int tp, int tn, int fp, int fn);

    std::array<float, kFeatureDimension> mean_{};
    std::array<float, kFeatureDimension> stdDev_{};
    cv::Ptr<cv::ml::SVM> svm_;
    bool trained_ = false;
};

} // namespace melanoma::core
