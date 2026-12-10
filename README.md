# High-Entropy Alloy Microstructure Classification

**ENGR 501 · Self-defined deep learning project**

Predicting experimentally reported high-entropy alloy (HEA) microstructure classes (**BCC**, **FCC**, or **Mixed/Other**) using chemical composition, and testing whether processing-method information helps. The project compares **PyTorch neural networks**, **Random Forest**, and **Logistic Regression** on the same alloy-formula-grouped train/validation/test split.

## Key findings from the submitted Colab run

- **1,545** original data rows; **1,402** with an observed microstructure label.
- Three classes: **468 BCC**, **267 FCC**, and **667 Mixed/Other**.
- Data partition: **1,038 training**, **164 validation**, **200 test** records. The notebook groups identical `FORMULA` strings so the same string does not cross partitions.
- **Experiment A:** 28 normalized chemical-composition fractions. **Experiment B:** those fractions plus 6 one-hot-encoded processing categories (34 features).
- **Best validation model:** composition-only PyTorch DNN (**DNN_A**) with validation **macro F1 = 0.7817** and accuracy **0.8232**.
- **Held-out test performance of DNN_A:** accuracy **0.7700**, macro F1 **0.7271**, macro precision **0.7347**, macro recall **0.7243**. This model correctly classified 154/200 test records.
- Adding processing data reduced **DNN validation macro F1** in this run (**0.7817 → 0.7535**). This is an observation for this split and implementation, not a causal conclusion.

### Validation comparison (same validation set)

| Model | Features | Accuracy | Macro F1 |
|---|---|---:|---:|
| PyTorch DNN | A | 0.823 | 0.782 |
| PyTorch DNN | B | 0.780 | 0.753 |
| Random Forest | B | 0.726 | 0.702 |
| Logistic Regression | A | 0.671 | 0.647 |
| Random Forest | A | 0.677 | 0.642 |
| Logistic Regression | B | 0.646 | 0.625 |

**Important:** all six configurations were compared on validation data, but the **test set was used only for the model selected by validation macro F1**. Test scores for the other five models are not provided and should not be inferred.

![Validation model comparison](results/figures/validation_model_comparison.png)

![Held-out confusion matrix](results/figures/final_test_confusion_matrix.png)

## Repository contents

```text
.
├── README.md                                  # Project guide and findings
├── requirements.txt                           # Python libraries
├── .gitignore                                 # Keep data/model artifacts out of accidental commits
├── notebooks/
│   └── ENGR_501_Self_Defined_Project.ipynb    # Complete executed project source
├── data/
│   └── README.md                              # Dataset citation and download instructions
├── models/
│   └── README.md                              # How to regenerate model checkpoints
├── results/
│   ├── all_models_validation_comparison.csv
│   ├── composition_only_training_history.csv
│   ├── composition_processing_training_history.csv
│   ├── final_test_metrics.csv
│   ├── final_classification_report.csv
│   ├── final_test_predictions.csv
│   ├── selected_model.json
│   └── figures/                               # Loss curves and classification figures
├── report/
│   └── HEA_Microstructure_IEEE_Report.pdf
└── scripts/
    └── check_results.py                      # Validate the committed result artifacts
```

The notebook is the **single source of truth** for data processing, model training, and figure generation; it contains all implemented source code. Other files are saved outputs or documentation.

## Reproduce the experiments in Google Colab (recommended)

1. Download the original dataset from [Kaggle: High Entropy Alloys – Properties](https://www.kaggle.com/datasets/sethpointaverage/high-entropy-alloys-properties). Keep the CSV named **`High Entropy Alloy Properties.csv`**.
2. Open [Google Colab](https://colab.research.google.com/) and select **File → Upload notebook**. Choose `notebooks/ENGR_501_Self_Defined_Project.ipynb` from this repository.
3. In Colab, open the **Files** sidebar and upload `High Entropy Alloy Properties.csv` into the current Colab working directory (typically `/content`). The notebook's first cell reads this exact filename using `pd.read_csv(...)`.
4. If packages are missing or incompatible, use a setup cell in Colab: `!pip install -r requirements.txt` after uploading `requirements.txt` into the working directory, or install its package names individually. Colab generally provides most libraries already.
5. Select **Runtime → Run all** and allow the notebook to train models and save outputs. Running from the first cell is important, as the later cells depend on variables defined earlier.
6. After completing all cells, inspect the `models/` folder and `results/` folder created in the Colab runtime. The final cell downloads a ZIP of the `results/` folder.
7. Compare the new validation and test metrics to the committed CSV artifacts. Exact match may depend on the Python/library environment and available compute device; report meaningful deviations rather than silently replacing the original results.

**Colab note:** `Google Colab` sessions are temporary. Download the `results` ZIP and model checkpoint files before ending the session if you need to retain them. The notebook's last cell uses `google.colab.files`; when running locally, skip that Colab-specific download cell.

## Model and evaluation details

- **Target labels:** `BCC = 0`, `FCC = 1`, `Mixed/Other = 2`. Unreported microstructure rows are excluded.
- **Formula features:** a parser extracts and normalizes elemental amounts from the `FORMULA` column; absent elements are zero.
- **Preprocessing:** `StandardScaler` is fitted on training composition features only. Experiment B additionally one-hot encodes processing categories with unknown categories ignored.
- **Split:** two `StratifiedGroupKFold` operations with seeds 42 and 43. Groups are exact formula strings. These splits yielded **1,038/164/200** records; grouped folds do not guarantee exact 64/16/20 proportions.
- **DNN:** input → 64 ReLU units → dropout (0.2) → 32 ReLU units → 3 logits; Adam (learning rate 0.001, weight decay 0.0001), weighted cross-entropy, batch size 32, at most 150 epochs, patience 20 based on validation macro F1.
- **Baselines:** Logistic Regression (class-balanced) and Random Forest (300 trees, minimum leaf size 2, class-weighted).
- **Selection metric:** highest **validation macro F1** with validation accuracy as tie-breaker; only the selected model is assessed on the test set.

## Figures and detailed results

| Artifact | File |
|---|---|
| Six-model validation table | [CSV](results/all_models_validation_comparison.csv) |
| Final test metrics | [CSV](results/final_test_metrics.csv) |
| Test classification report | [CSV](results/final_classification_report.csv) |
| Per-alloy test predictions | [CSV](results/final_test_predictions.csv) |
| Validation model comparison | [PNG](results/figures/validation_model_comparison.png) |
| DNN training curves | [Composition](results/figures/composition_only_loss.png), [Composition + processing](results/figures/composition_processing_loss.png) |
| Test confusion matrix | [PNG](results/figures/final_test_confusion_matrix.png) |
| Per-class test F1 | [PNG](results/figures/per_class_f1_scores.png) |
| IEEE technical report | [PDF](report/HEA_Microstructure_IEEE_Report.pdf) |

For an integrity check of the archived results from the repo root, run:

```bash
python scripts/check_results.py
```

## Limitations

- **Mixed/Other** combines multiple microstructural outcomes and is not a single homogeneous physical phase.
- There are only **21 FCC examples** in the held-out test set. Class-level statistics are therefore uncertain.
- The grouped split prevents overlap in **literal formula strings**, not necessarily all chemically equivalent formulas written differently or related alloy families.
- A literature-compiled dataset may contain differences in reported processing, measurement protocols, and composition records.
- The findings are from **one grouped split / random seed**, so they should not be interpreted as a universal ranking of algorithms.
- The results measure **prediction**, not proof that processing method causally determines a phase.

## Data availability and credit

- Data access: [Kaggle – High Entropy Alloys Properties](https://www.kaggle.com/datasets/sethpointaverage/high-entropy-alloys-properties).
- Original dataset publication: C. K. H. Borg *et al.*, “Expanded dataset of mechanical properties and observed phases of multi-principal element alloys,” *Scientific Data*, vol. 7, article 430, 2020. DOI: [10.1038/s41597-020-00768-9](https://doi.org/10.1038/s41597-020-00768-9).
- Original data and literature references are discussed in the technical report.

The raw Kaggle CSV is **not included** in this repository package, to avoid reposting data without first confirming its redistribution terms. Download it from the linked source when reproducing the notebook.

## Reuse / authorship

This is a course project and a technical portfolio demonstration. No open-source code license is declared in this repository package; permission to reuse code is not automatically granted. The student can add an appropriate license if desired and permitted by the instructor and any collaborators.
