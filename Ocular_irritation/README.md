# Ocular irritation modeling pipeline

A comprehensive machine learning pipeline for ocular irritation prediction with statistical analyses and detailed visualizations.

## Features

- **7 Molecular Descriptors**: Morgan, MACCS, RDKit, Mordred, ChemBERTa, MolFormer, SMILES (pass-through for D-MPNN)
- **9 ML Models**: KNN, SVM, Bayesian, Logistic Regression, Random Forest, LightGBM, XGBoost, TabPFN, D-MPNN
- **Rigorous Cross-Validation**: Five-times repeated five-fold cross-validation
- **Descriptor Caching**: Automatic caching of computed descriptors for faster re-runs

## Installation

### Prerequisites

- Python 3.12
- CUDA 12.9.1

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/BHSAI/explainableQSAR.git explainableQSAR
cd explainableQSAR/Ocular_irritation

# Create virtual environment (Recommended)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --no-cache-dir --no-deps -r requirements.txt

# Install CUDA-enabled version of LightGBM (Optional)
pip install --force-reinstall --no-deps lightgbm --no-binary lightgbm --config-settings=cmake.define.USE_CUDA=ON 
```

**For TabPFN, accept the model license and configure the access token in Hugging Face during first time use (for details see https://docs.priorlabs.ai/how-to-access-gated-models)**

## Quick Start

### Step 1: Data Preprocessing

If you have preprocessed training and test molecular data, you can skip Step 1 and go to Step 2. If you have raw molecular data that needs cleaning, standardization, and splitting:

```bash
python preprocess_data.py --input datasets/raw_data/eye_irritation_afrl.csv \
                          --output-dir datasets/preprocessed_data/ \
                          --test-size 0.20 --random-state 42 --label-col "Activity"
```

### Step 2: Five-times repeated five-fold cross-validation and hyperparameter optimization.

Run the five-times repeated five-fold cross-validation to identify the best model/descriptor combination:

```bash
python train_and_test.py --train datasets/preprocessed_data/train_df.csv \
                         --test datasets/preprocessed_data/test_df.csv \
                         --results results/cv_results \
                         --output results/final_model \
                         --models "DMPNN;LightGBM[default_loss],KNN,SVM,Bayesian,LogisticRegression,RandomForest,XGBoost,TabPFN" \
                         --cv_only
```

Five-times repeated five-fold cross-validation and hyperparameter optimization results can be found at `cv_results/per_fold_results.csv`.

### Step 3: Model testing

After cross-validation identifies the best models for each machine learning algorithm, re-train them on full training data and evaluate them on test set:

```bash
python train_and_test.py --train datasets/preprocessed_data/train_df.csv \
                         --test datasets/preprocessed_data/test_df.csv \
                         --results results/cv_results \
                         --output results/test_results \
                         --models "DMPNN;LightGBM[default_loss],KNN,SVM,Bayesian,LogisticRegression,RandomForest,XGBoost,TabPFN" \
                         --test_only --save_test_model
```

Model testing results can be found at `test_results/test_results.csv`.

### Step 4: Retraining a production model

After identifying the model with the best generalizability, retrain the model on the entire avaiable dataset.

```bash
python train_and_test.py --train datasets/preprocessed_data/train_df.csv \
                         --test datasets/preprocessed_data/test_df.csv \
                         --results results/cv_results \
                         --output results/final_model \
                         --models TabPFN \
                         --descriptors Mordred
                         --test_only --save_final_model
```
The final production model can be found at `results/final_model/`.

### Step 5: Makeing predicitons using the production model

The input file needs to be a csv file with your SMILES strings saved in the 'SMILES' column.

```bash
python prediction.py --file datasets/preprocessed_data/test_df.csv
```
The predictions are saved at `results/final_model/prediction.csv`.


## Configuration

### Edit `Config` Class in `config.py`

All pipeline settings are in the `Config` class at the top of `config.py`. Modify these to customize the pipeline without touching other files.
