"""
Train Final Model and Evaluate on Test Set
===========================================

Single-step script to train final model and evaluate on predefined test set.
Use AFTER cross-validation has identified the best model/descriptor combination.

Takes both training and test data in one go:
1. Trains model on ALL training data
2. Evaluates on test set
3. Saves model and results

"""

import argparse
import ast
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from torch.utils.data import TensorDataset

from config import Config
from featurizers.descriptors import DescriptorGenerator
from models.hyperparameters import HyperparameterFactory
from models.model_factory import ModelFactory
from pipeline.pipeline import ToxicityPipeline
from pipeline.dataset import GNNDataset

warnings.filterwarnings("ignore")


# ============================================================================
# Helper Functions
# ============================================================================


def load_and_validate_data(filepath, dataset_name="Data"):
    """Load and validate SMILES data with labels."""
    print(f"\n{'='*80}", flush=True)
    print(f"LOADING {dataset_name.upper()}", flush=True)
    print(f"{'='*80}", flush=True)

    df = pd.read_csv(filepath)
    print(f"  Total samples: {len(df)}", flush=True)

    # Validate columns
    if "SMILES" not in df.columns or "CLASS" not in df.columns:
        raise ValueError(f"CSV must have 'SMILES' and 'CLASS' columns. " f"Found: {df.columns.tolist()}")

    # Validate SMILES
    valid_smiles = []
    valid_labels = []

    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["SMILES"])
        if mol is not None:
            valid_smiles.append(row["SMILES"])
            valid_labels.append(row["CLASS"])

    print(f"  Valid SMILES: {len(valid_smiles)}", flush=True)
    print(f"  Invalid SMILES: {len(df) - len(valid_smiles)}", flush=True)

    if len(valid_smiles) == 0:
        raise ValueError(f"No valid SMILES found in {filepath}")

    # Check class balance
    labels = np.array(valid_labels)
    n_pos = np.sum(labels == 1)
    n_neg = np.sum(labels == 0)
    print(f"  Class 0: {n_neg} ({100*n_neg/len(labels):.1f}%)", flush=True)
    print(f"  Class 1: {n_pos} ({100*n_pos/len(labels):.1f}%)", flush=True)

    return valid_smiles, labels


# ============================================================================
# Main Pipeline
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Train final model and evaluate on test set (single step)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Auto-select best model from CV results
    python train_and_test.py \\
        --train train.csv \\
        --test test.csv \\
        --results cv_results/ \\
        --output final_model/
    
    # Manual model/descriptor selection
    python train_and_test.py \\
        --train train.csv \\
        --test test.csv \\
        --descriptor Morgan \\
        --model XGBoost \\
        --output final_model/
    
    # Use different metric for best model selection
    python train_and_test.py \\
        --train train.csv \\
        --test test.csv \\
        --results cv_results/ \\
        --metric MCC \\
        --output final_model/

Input CSV format (both train and test):
    SMILES,CLASS
    CCO,0
    CC(=O)O,1
    ...

        """,
    )

    # Required inputs
    parser.add_argument("--train", required=True, help="Training data CSV (SMILES, CLASS)")
    parser.add_argument("--test", required=True, help="Test data CSV (SMILES, CLASS)")
    parser.add_argument("--output", required=True, help="Output directory")

    # Model selection (mutually exclusive)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--results", help="CV results directory (auto-select best model)")
    group.add_argument("--descriptor", help="Descriptor type (manual selection)")
    parser.add_argument("--model", help="Model type (required with --descriptor)")

    # Additional options
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cv_only", action="store_true", help="Only run repeated CV without testing on the holdout set")
    group.add_argument("--test_only", action="store_true", help="Only run holdout test without running repeated CV")

    parser.add_argument("--models", default=None, required=False, help="Models to be runned. Set to None to enable all models")

    parser.add_argument("--descriptors", default=None, required=False, help="Descriptor to be runned. Set to None to enable all descriptors")

    parser.add_argument("--prefix", default="", help="Filename prefix of result CSV files. Default to empty string")

    parser.add_argument("--save_test_model", action="store_true", help="Whether to save the model that is refit with 80% data and is used to predict the holdout 20% test data")

    parser.add_argument("--save_final_model", action="store_true", help="Whether to save the model that is refit with 100% data")

    parser.add_argument("--opencl_id", default=None, required=False)

    parser.add_argument("--load_hpo", action="store_true", help="Whether to only load the results of the HPO")
    parser.add_argument("--hpo_only", action="store_true", help="Whether to only run HPO part")

    args = parser.parse_args()

    # Validate
    if args.descriptor and not args.model:
        parser.error("--model required with --descriptor")
    if args.model and not args.descriptor:
        parser.error("--descriptor required with --model")

    if args.opencl_id is not None:
        Config.LIGHTGBM_DEVICE_ID = int(args.opencl_id)

    if args.descriptors is not None:
        Config.DESCRIPTORS = args.descriptors.split(",")
        Config.MODELS = [
            ("KNN", Config.DESCRIPTORS),
            ("SVM", Config.DESCRIPTORS),
            ("Bayesian", Config.DESCRIPTORS),
            ("LogisticRegression", Config.DESCRIPTORS),
            ("RandomForest", Config.DESCRIPTORS),
            ("LightGBM[default_loss]", Config.DESCRIPTORS),
            ("LightGBM[Focal_loss]", Config.DESCRIPTORS),
            ("LightGBM[LA_loss]", Config.DESCRIPTORS),
            ("LightGBM[LDAM_loss]", Config.DESCRIPTORS),
            ("LightGBM[EQ_loss]", Config.DESCRIPTORS),
            ("XGBoost", Config.DESCRIPTORS),
            ("TabPFN", Config.DESCRIPTORS),
            ("VNN", ["Morgan"]),  # baseline
            ("GCN", ["torch_geometric"]),
            ("GAT", ["torch_geometric"]),
            ("GIN", ["torch_geometric"]),
            ("DMPNN", ["chemprop"]),
            ("ChemBERTa_PEFT", ["ChemBERTa_PEFT"]),
        ]

    if args.models is not None:
        selected_models = args.models.replace(";", ",").split(",")
        Config.MODELS = [pair for pair in Config.MODELS if pair[0] in selected_models]

        Config.PARALLEL_MODELS = []
        count = 0
        for child_models in args.models.split(";"):
            selected_models = child_models.split(",")
            if len(selected_models) > 0:
                Config.PARALLEL_MODELS.append((count, selected_models))
                count += 1

    if args.prefix:
        Config.FILENAME_PREFIX = args.prefix + "-"

    if args.load_hpo:
        Config.MAX_NUM_TRIALS = 0
        Config.MAX_PEFT_NUM_TRIALS = 0

    if args.hpo_only:
        # skip the extra repeated CV
        Config.N_REPEATS = Config.HPO_CV_REPEATS

    print(f"Enabled Models:\n    {"\n    ".join(f"{pair[0]}: {pair[1]}" for pair in Config.MODELS)}", flush=True)

    if args.results:
        if args.test_only:
            hp_results = pd.read_csv(os.path.join(args.results, f"{Config.FILENAME_PREFIX}hp_results.csv"))
            hp_results["hyerparameters"] = hp_results["hyerparameters"].apply(ast.literal_eval)

            best_hyerparameters = []

            model_map = dict(Config.MODELS)

            for _, row in hp_results.iterrows():
                if row["model_name"] in model_map and row["descriptor_name"] in model_map[row["model_name"]]:
                    best_hyerparameters.append(row.to_dict())
        else:
            pipeline = ToxicityPipeline(args.train, args.results)
            best_hyerparameters = pipeline.run()
    else:
        best_hyerparameters = [
            {
                "descriptor_name": args.descriptor,
                "model_name": args.model,
                "hyerparameters": HyperparameterFactory.get_default_hp(args.model),
            }
        ]

    if args.cv_only or args.hpo_only:
        return

    train_smiles, y_train = load_and_validate_data(args.train, "Training Data")
    test_smiles, y_test = load_and_validate_data(args.test, "Test Data")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "descriptor_cache"

    runtime_cache_dir = Path(os.path.join(output_dir, "runtime_cache"))
    runtime_cache_dir.mkdir(parents=True, exist_ok=True)

    desc_gen = DescriptorGenerator(cache_dir=cache_dir)

    results = []

    for hp_dict in best_hyerparameters:
        model_name = hp_dict["model_name"]
        descriptor_name = hp_dict["descriptor_name"]
        hyerparameters = hp_dict["hyerparameters"]
        # Combine SMILES to ensure consistent feature space
        all_smiles = train_smiles + test_smiles

        # Generate descriptors on ALL data
        X_all = desc_gen.generate(descriptor_name, all_smiles)

        # Split back into train/test
        n_train = len(train_smiles)

        if isinstance(X_all, GNNDataset):
            X_train, X_test = X_all.split(n_train)
        elif isinstance(X_all, TensorDataset):
            X_train, X_test = TensorDataset(*X_all[:n_train]), TensorDataset(*X_all[n_train:])
        else:
            X_train, X_test = X_all[:n_train], X_all[n_train:]

        # Create model using ModelFactory
        model = ModelFactory.create(model_name, hyerparameters, descriptor_name)
        # Metrics
        test_metrics = ModelFactory.train_and_evaluate(
            -1,
            runtime_cache_dir,
            model,
            model_name,
            descriptor_name,
            X_train,
            X_test,
            y_train,
            y_test,
            Config.RANDOM_STATE,
            output_dir=output_dir if args.save_test_model else None,
        )

        # Store
        results.append(
            {
                "Descriptor": descriptor_name,
                "Model": model_name,
                "hyerparameters": hyerparameters,
                **test_metrics,
            }
        )

        if args.save_final_model:
            model = ModelFactory.create(model_name, hyerparameters, descriptor_name)
            y_all = np.concatenate([y_train, y_test])
            ModelFactory.train_and_evaluate(
                -2,
                runtime_cache_dir,
                model,
                model_name,
                descriptor_name,
                X_all,
                X_test,
                y_all,
                y_test,
                Config.RANDOM_STATE,
                output_dir=output_dir,
                is_final_model=True,
            )

    # Save test metrics
    print(f"{results = }", flush=True)
    results_df = pd.DataFrame(results)
    results_file = os.path.join(output_dir, Config.FILENAME_PREFIX + Config.TEST_RESULTS_FILENAME)
    results_df.to_csv(results_file, index=False)


if __name__ == "__main__":
    main()
