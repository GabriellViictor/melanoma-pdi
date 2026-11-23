#pragma once

#include <array>
#include <cstdint>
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

    int totalEvaluated = 0;
    double accuracy = 0.0;              // (TP + TN) / Total
    double sensitivity = 0.0;           // TP / (TP + FN) (Recall para classe Malignant)
    double specificity = 0.0;           // TN / (TN + FP) (Taxa de acerto em Benign)
    double precision = 0.0;             // TP / (TP + FP)
    double f1Score = 0.0;               // 2 * P * R / (P + R)
};

// Amostra estritamente cega para inferência: contém APENAS descritores numéricos extraídos dos pixels,
// sem ID, caminho de arquivo ou rótulo verdadeiro (impede em tempo de compilação qualquer "peeking").
struct BlindFeatureSample {
    MorphologicalFeatures morph;
    ColorFeatures color;
};

struct ClassifierSample {
    std::string id;
    io::DatasetSplit split = io::DatasetSplit::Train;
    io::LesionClass groundTruthLabel = io::LesionClass::Benign;
    MorphologicalFeatures morph;
    ColorFeatures color;
};

struct SplitIntegrityReport {
    std::size_t trainCount = 0;
    std::size_t validationCount = 0;
    std::size_t testCount = 0;
    std::size_t overlappingPaths = 0;
    std::size_t duplicateImageHashes = 0;
    bool strictlyDisjoint = false;
};

class LesionClassifier {
public:
    static constexpr std::size_t kFeatureDimension = 20;

    // 1. Índice determinístico de complexidade morfológica-cromática ABCD (caráter estritamente não clínico)
    static AbcdCharacterizationScore computeAbcdScore(const MorphologicalFeatures& morph,
                                                      const ColorFeatures& color,
                                                      double threshold = 4.75);

    // 2. Calibração do limiar ótimo ABCD estritamente sobre o conjunto de validação (separado do treino e teste)
    static double calibrateAbcdThreshold(const std::vector<ClassifierSample>& validationSamples);

    // 3. Montagem do vetor numérico de 20 atributos ABCD + Cor para aprendizado supervisionado
    static std::array<float, kFeatureDimension> toFeatureVector(const MorphologicalFeatures& morph,
                                                                const ColorFeatures& color);

    // 4. Treinamento dos classificadores supervisionados (Z-score + Minimum Distance + SVM Linear)
    //    Se `validationSamples` não for vazio, o parâmetro C da SVM e o limiar ABCD são selecionados
    //    exclusivamente no conjunto de validação (divisão em 3 vias: Treino / Validação / Teste).
    bool trainSvm(const std::vector<ClassifierSample>& trainSamples,
                  const std::vector<ClassifierSample>& validationSamples = {},
                  double cParam = 0.02);

    // 5. Persistência do modelo treinado em disco (.yml) para inferência em novas imagens avulsas
    bool saveModel(const std::filesystem::path& modelPath) const;
    bool loadModel(const std::filesystem::path& modelPath);

    // 6. Inferência estritamente cega (recebe APENAS características numéricas dos pixels, sem rótulo/ID)
    static io::LesionClass predictAbcdBlind(const BlindFeatureSample& sample, double threshold = 4.75);
    io::LesionClass predictMinDistBlind(const BlindFeatureSample& sample) const;
    io::LesionClass predictSvmBlind(const BlindFeatureSample& sample) const;
    io::LesionClass predictSvm(const MorphologicalFeatures& morph, const ColorFeatures& color) const;

    // 7. Predição em lote estritamente cega (sem acesso aos rótulos verdadeiros durante a inferência)
    static std::vector<io::LesionClass> predictAbcdBatchBlind(const std::vector<BlindFeatureSample>& blindSamples,
                                                              double threshold = 4.75);
    std::vector<io::LesionClass> predictMinDistBatchBlind(const std::vector<BlindFeatureSample>& blindSamples) const;
    std::vector<io::LesionClass> predictSvmBatchBlind(const std::vector<BlindFeatureSample>& blindSamples) const;

    // 8. Comparação pós-inferência entre predições cegas e rótulos verdadeiros mantidos separados
    static ClassificationMetrics computeMetricsFromPredictions(const std::vector<io::LesionClass>& predictions,
                                                               const std::vector<io::LesionClass>& groundTruthLabels,
                                                               const std::vector<bool>& validMask = {});

    // 9. Atalhos de avaliação
    static ClassificationMetrics evaluateAbcdBaseline(const std::vector<ClassifierSample>& samples,
                                                      double threshold = 4.75);
    ClassificationMetrics evaluateMinDist(const std::vector<ClassifierSample>& samples) const;
    ClassificationMetrics evaluateSvm(const std::vector<ClassifierSample>& samples) const;

    // 10. Auditoria anti-vazamento (hash FNV-1a 64-bit dos bytes das imagens e caminhos disjuntos entre 3 partições)
    static std::uint64_t computeImageHash(const cv::Mat& image);
    static SplitIntegrityReport verifyThreeWayDisjointness(const std::vector<io::ImageEntry>& trainEntries,
                                                           const std::vector<std::uint64_t>& trainHashes,
                                                           const std::vector<io::ImageEntry>& valEntries,
                                                           const std::vector<std::uint64_t>& valHashes,
                                                           const std::vector<io::ImageEntry>& testEntries,
                                                           const std::vector<std::uint64_t>& testHashes);

    bool isTrained() const { return trained_; }
    double calibratedAbcdThreshold() const { return calibratedAbcdThreshold_; }
    double selectedSvmC() const { return selectedSvmC_; }

private:
    static ClassificationMetrics finalizeMetrics(int tp, int tn, int fp, int fn);
    std::array<float, kFeatureDimension> standardize(const std::array<float, kFeatureDimension>& raw) const;

    std::array<float, kFeatureDimension> mean_{};
    std::array<float, kFeatureDimension> stdDev_{};
    std::array<float, kFeatureDimension> benignPrototype_{};     // Vetor protótipo (Classificador de Distância Mínima)
    std::array<float, kFeatureDimension> malignantPrototype_{};  // Vetor protótipo (Classificador de Distância Mínima)
    double calibratedAbcdThreshold_ = 4.75;
    double selectedSvmC_ = 0.02;
    cv::Ptr<cv::ml::SVM> svm_;
    bool trained_ = false;
};

} // namespace melanoma::core
