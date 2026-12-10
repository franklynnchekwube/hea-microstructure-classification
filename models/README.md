# How to reproduce trained model files

The **executed Colab notebook** in `notebooks/` generates the trained PyTorch neural networks and classical machine-learning baselines. We do not provide checkpoints in this package because the uploaded results archive contained **metrics and figures, but no model files**. Do not substitute checkpoint files from a different experimental run.

Run the notebook from top to bottom (after downloading/uploading the dataset) to regenerate model artifacts. The notebook writes files such as:

- `models/composition_only_dnn.pt` (selected DNN_A model)
- `models/composition_processing_dnn.pt`
- `models/Logistic_Regression_A.joblib`
- `models/Random_Forest_A.joblib`
- `models/Logistic_Regression_B.joblib`
- `models/Random_Forest_B.joblib`

It also writes preprocessing files such as `scaler_composition_only.joblib` and `preprocessor_composition_processing.joblib` in the Colab working directory.

When a run completes, download these files from Colab if you wish to store the checkpoints. Only load `.pt` and `.joblib` artifacts from trusted sources.
