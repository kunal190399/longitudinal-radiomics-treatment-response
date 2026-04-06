# AI-Driven Treatment Response Prediction from Longitudinal Radiomic Signatures

A machine learning pipeline for predicting patient treatment response from longitudinal radiomic feature trajectories — modelling how tumour characteristics change over time under therapy, and identifying early radiomic signatures that predict complete response, partial response, stable disease, or progressive disease.

---

## Overview

Detecting cancer is only the first challenge. The second — equally critical — is predicting how a specific patient will respond to a specific treatment. Chemotherapy, radiotherapy, immunotherapy, and targeted therapies all produce different response patterns in different patients. Selecting the wrong treatment wastes precious time while the disease progresses.

Radiomics offers a powerful approach to this problem: by extracting quantitative features from sequential scans taken before and during treatment, we can track how tumour biology evolves under therapy. Features that change rapidly in the first weeks of treatment often predict final outcome months before standard clinical assessment.

This project builds a complete longitudinal radiomic analysis pipeline:

- **Temporal feature tracking** — how do radiomic signatures evolve across four treatment timepoints?
- **Delta-radiomics** — computing feature change rates as predictive signals
- **Treatment response prediction** — classifying patients as Complete Response, Partial Response, Stable Disease, or Progressive Disease
- **Survival analysis** — connecting radiomic trajectories to progression-free survival
- **Personalised treatment recommendation** — which treatment pathway does the AI recommend, and with what confidence?

---

## Why This Complements Cancer Detection

Cancer detection (is this malignant?) and treatment response prediction (will this patient respond to therapy?) are distinct but deeply connected problems. A complete AI co-pilot for clinical oncology needs both:

```
Detection pipeline          →    Response prediction pipeline
(Is it cancer?)                  (What treatment? Will it work?)
        ↓                                   ↓
Radiomic feature extraction      Longitudinal radiomic trajectories
Single timepoint                 Multiple timepoints (T0, T1, T2, T3)
Binary classification            4-class classification + survival
```

This project focuses on the response prediction side — the treatment decision support component of the doctoral research.

---

## Response Categories (RECIST Criteria)

| Category | Abbreviation | Definition | Prognosis |
|---|---|---|---|
| Complete Response | CR | All target lesions disappear | Best |
| Partial Response | PR | ≥30% reduction in lesion size | Good |
| Stable Disease | SD | Neither sufficient shrinkage nor growth | Moderate |
| Progressive Disease | PD | ≥20% increase or new lesions | Poor |

---

## Pipeline

```
Patient cohort (n=400) with baseline scan and 3 follow-up scans
        ↓
Longitudinal radiomic feature extraction at T0, T1, T2, T3
(Volume, entropy, SUV, ADC, shape, texture at each timepoint)
        ↓
Delta-radiomics computation
(ΔFeature = (Feature_T1 - Feature_T0) / Feature_T0)
        ↓
Feature trajectory visualisation
(How do different response groups diverge over time?)
        ↓
Treatment response classifier (CR / PR / SD / PD)
        ↓
Survival analysis — Kaplan-Meier curves by response group
        ↓
Personalised treatment recommendation engine
(Which of 3 treatment pathways best matches this patient's radiomic profile?)
        ↓
Clinical decision support output
(Response probability, confidence interval, recommended pathway, key features)
```

---

## Key Features

### Baseline radiomic features (T0)
- Tumour volume, surface area, sphericity, compactness
- PET SUVmax, SUVmean, total lesion glycolysis
- MRI ADC mean and minimum (diffusion restriction)
- CT texture entropy, GLCM energy, wavelet features
- Vascularisation index from Doppler ultrasound

### Delta-radiomic features (T0→T1 change rates)
- ΔVolume — early volumetric response
- ΔSUV — metabolic response (often predicts outcome before anatomic change)
- ΔADC — diffusion changes under therapy
- ΔTexture — heterogeneity evolution

### Treatment pathways modelled
- **Pathway A:** Chemotherapy + radiotherapy (standard)
- **Pathway B:** Immunotherapy + targeted therapy
- **Pathway C:** Surgery + adjuvant chemotherapy

---

## Outputs

| File | Description |
|---|---|
| `longitudinal_trajectories.png` | Feature evolution over 4 timepoints by response group |
| `delta_radiomics.png` | Delta-feature distributions and predictive power |
| `response_prediction.png` | Classifier performance, confusion matrix, feature importance |
| `treatment_recommendation.png` | Personalised recommendation dashboard with confidence |

---

## Requirements

```bash
pip install scikit-learn pandas numpy matplotlib seaborn lifelines umap-learn
```

| Library | Purpose |
|---|---|
| lifelines | Kaplan-Meier survival analysis |
| scikit-learn | ML classification, explainability |
| matplotlib / seaborn | Longitudinal visualisation |

---

## Usage

```bash
jupyter notebook treatment_response_prediction.ipynb
```

---

## Distinction from the Cancer Detection Project

| Aspect | Cancer Detection | Treatment Response |
|---|---|---|
| Question | Is this tissue malignant? | Will this patient respond to treatment? |
| Timepoints | Single scan | Longitudinal (T0, T1, T2, T3) |
| Output | Binary (benign/malignant) | 4-class RECIST + survival |
| Clinical use | Diagnosis | Treatment planning and monitoring |
| Key innovation | Multi-modal fusion | Delta-radiomics + temporal trajectory |
| AI approach | Classification + calibration | Longitudinal ML + survival analysis |

Together the two projects cover the full AI co-pilot pipeline: detection → decision support.

---

## Connection to PhD Research

This project addresses the **treatment decision support** component of the doctoral studentship on Integrating Multi-Modal Radiomics and AI Co-Pilot Software to Accelerate Cancer Detection and Improve Treatment Decision-Making at the University of Plymouth.

Specifically it connects to PhD objectives:

- **Objective 4:** Build evidence-based treatment recommendation systems using radiomic signatures and clinical guidelines — this project demonstrates personalised pathway recommendation from longitudinal radiomic profiles
- **Objective 5:** Conduct rigorous clinical validation through retrospective and prospective studies — the longitudinal design mirrors how real clinical validation studies are structured
- **Objective 6:** Assess generalisability across diverse populations — survival analysis by demographic subgroup is built into the pipeline

**Next steps toward the PhD:**
- Apply to real TCIA (The Cancer Imaging Archive) longitudinal datasets
- Implement deep learning temporal models (LSTMs, Transformers) for radiomic sequence modelling
- Integrate clinical metadata (age, stage, biomarkers) with imaging features
- Validate against RECIST assessments from NHS clinical partner data
- Extend survival analysis to overall survival and disease-free survival endpoints

---

## References

Bodalal, Z., et al. (2019). Radiogenomics: bridging imaging and genomics. *Abdominal Radiology*, 44(6), 1960-1984.

Zwanenburg, A., et al. (2020). The Image Biomarker Standardization Initiative. *Radiology*, 295(2), 328-338.

Fave, X., et al. (2017). Delta-radiomics in head and neck cancer patients: a predictor of overall survival after radiotherapy. *PLOS ONE*, 12(8), e0182787.

Kaplan, E. L., & Meier, P. (1958). Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association*, 53(282), 457-481.

van Leersum, C. M., & Maathuis, C. (2025). Human centred explainable AI decision-making in healthcare. *Journal of Responsible Technology*, 21, 100108.

---

## Author

**Kunal Kamble**
MSc Advanced Computer Science, University of Liverpool
[LinkedIn](https://linkedin.com/in/kunal-kamble19) | [Email](mailto:kamblekunal165@gmail.com) | [GitHub](https://github.com/kunal190399)

*Built as a companion project to the Multimodal Radiomics AI Co-Pilot pipeline, in preparation for the PhD studentship on AI-enhanced cancer detection and treatment decision support at the University of Plymouth, supervised by Dr Vassilis Cutsuridis.*
