#ifndef Vcb_SL_h
#define Vcb_SL_h

#include <array>
#include <Vcb/Vcb.h>

class Vcb_SL : public Vcb 
{
public:
    struct KinematicFitterResult
    {
        int status;
        float chi2;
        int best_had_t_b_idx;
        int best_lep_t_b_idx;
        int best_had_w1_idx;
        int best_had_w2_idx;
        TLorentzVector fitted_had_t_b;
        TLorentzVector fitted_lep_t_b;
        TLorentzVector fitted_had_w1;
        TLorentzVector fitted_had_w2;
        TLorentzVector fitted_lep;
        TLorentzVector fitted_neu;
        float best_neu_pz;
    };

    inline bool CheckChannel() override
    {
        if (channel!=Channel::El && channel!=Channel::Mu) return false;
        return true;
    };
    inline float MCNormalization() override { 
        if(channel == Channel::El) return MCweight()*ev.GetTriggerLumi(El_Trigger[DataEra.Data()]);
        else if(channel == Channel::Mu) return MCweight()*ev.GetTriggerLumi(Mu_Trigger[DataEra.Data()]);
        else throw std::runtime_error("Invalid channel");
    }
    bool PassBaseLineSelection(bool remove_flavtagging_cut = false, bool loose_cut = false) override;
    void FillKinematicFitterResult(const TString &histPrefix, float weight) override;
    std::variant<float, std::pair<float, float>> SolveNeutrinoPz(const Lepton &lepton, const Particle &met);
    void GetKineMaticFitterResult(const SelectedJetViewCollection &jets, Particle &MET, Lepton &lepton);
    RVec<int> FindTTbarJetIndices() override;
    tuple<int, float, RVec<unsigned int>, RVec<TLorentzVector>> FitKinFitter(const SelectedJetViewCollection &jets, const RVec<unsigned int> &permutation, Particle &neutrino, Lepton &lepton);
    void FillTrainingTree() override;
    void FillTemplateTrainingTree(const std::unordered_map<std::string, float> &weight_map) override;
    void FillHistogramsAtThisPoint(std::string_view histPrefix, float weight = 1.f) override;
    void FillTreeAtThisPoint(  std::string_view treePrefix, float MCNormalizationWeight,
    const std::unordered_map<std::string, float> &weight_map) override;
    void EnsureWcbNNEvaluated();
    void virtual CreateTrainingTree() override;
    void virtual CreateTemplateTrainingTree() override;
    RVec<RVec<unsigned int>> GetPermutations(const SelectedJetViewCollection &jets) override;
    void virtual InferONNX() override;
    bool virtual FillTabNetInfo(const TString &histPrefix, float weight) override;
    void virtual InferTabNet() override;
    bool virtual FillONNXRecoInfo(const TString &histPrefix, float weight) override;
    inline std::string GetRegionString() override
    {
        if(class_label == classCategory::Signal) return "SR";
        else if(class_label == classCategory::ttB) return "ttB";
        else if(class_label == classCategory::ttC || class_label == classCategory::tt){
            if(n_jets<=4) return "tt";
            else return "ttC";
        }
        else throw std::runtime_error("Invalid class label");
    }

    Vcb_SL();
    ~Vcb_SL() override = default;


    std::unordered_map<std::string, std::string> SL_Trigger;

    KinematicFitterResult best_KF_result;

    //Training Tree
    std::vector<float> Jet_Px;
    std::vector<float> Jet_Py;
    std::vector<float> Jet_Pz;
    std::vector<float> Jet_E;
    std::vector<float> Jet_M;
    std::vector<float> Jet_BvsC;
    std::vector<float> Jet_CvsB;
    std::vector<float> Jet_CvsL;
    std::vector<float> Jet_QvsG;
    std::vector<float> Jet_HFvLF;
    std::vector<float> Jet_BvC;
    std::vector<int> Jet_Category;
    std::vector<int> Jet_B_WP;
    std::vector<int> Jet_C_WP;
    std::vector<int> Jet_isTTbarJet;
    std::vector<int> Jet_ttbarJet_idx;
    std::vector<float> Jet_Pt;
    std::vector<float> Jet_Eta;
    std::vector<float> Jet_Phi;
    std::vector<float> Jet_ILR_Dim_1;
    std::vector<float> Jet_ILR_Dim_2;

    std::vector<int> edge_index_jet_jet0;
    std::vector<int> edge_index_jet_jet1;
    std::vector<float> deltaR_jet_jet;
    std::vector<float> invM_jet_jet;
    std::vector<float> cosTheta_jet_jet;

    std::vector<int> edge_index_jet_lepton0;
    std::vector<int> edge_index_jet_lepton1;
    std::vector<float> deltaR_jet_lepton;
    std::vector<float> invM_jet_lepton;
    std::vector<float> cosTheta_jet_lepton;

    std::vector<int> edge_index_jet_neutrino0;
    std::vector<int> edge_index_jet_neutrino1;
    std::vector<float> deltaR_jet_neutrino;
    std::vector<float> invM_jet_neutrino;
    std::vector<float> cosTheta_jet_neutrino;

    std::vector<int> edge_index_lepton_neutrino0;
    std::vector<int> edge_index_lepton_neutrino1;
    std::vector<float> deltaR_lepton_neutrino;
    std::vector<float> invM_lepton_neutrino;
    std::vector<float> cosTheta_lepton_neutrino;

    std::vector<int> parton_jet_assignment;

    Particle gen_neutrino;

    //infering ONNX
    static constexpr bool kUseILRJetFeatures = false;
    static constexpr int kMaxJetsForONNX = 8;
    static constexpr int kMomFeatDimILR = 7;       // pt, eta, sinphi, cosphi, m, ilr1, ilr2
    static constexpr int kMomFeatDimJetCategory = 17; // pt, eta, sinphi, cosphi, m, N0, L0, C0..C4, B0..B4
    static constexpr int kMomFeatDimONNX =
        kUseILRJetFeatures ? kMomFeatDimILR : kMomFeatDimJetCategory;

    enum class classCategory
    {
        Signal,
        tt,
        ttC,
        ttB
    };

    std::array<int,4> assignment;
    std::array<float, 6> class_score_logp;
    float detection_score_logp;
    float assignment_logp;
    classCategory class_label;
    bool onnx_inference_valid = false;
    float final_template_score = -1.f;

    // Reusable ONNX input buffers to minimize per-call allocations
    std::unordered_map<std::string, VariousArray> onnx_input_data;
    std::unordered_map<std::string, std::vector<int>> onnx_input_shape;

    // Reusable TabNet buffers
    std::unordered_map<std::string, VariousArray> tabnet_input_data;
    std::unordered_map<std::string, std::vector<int>> tabnet_input_shape;
    std::vector<float> tabnet_class_logits;
    std::vector<float> tabnet_class_scores;
    std::vector<float> tabnet_weighted_scores;

    // Cached ttbar matching info
    bool ttbar_indices_computed = false;

    // Cached Wcb classifier outputs shared by tree/hist filling paths
    std::array<float, 8> wcb_nn_scores = {};
    std::array<float, 8> wcb_nn_pre_softmax = {};
    int wcb_nn_category = -1;
    bool wcb_nn_cache_valid = false;

};

#endif
