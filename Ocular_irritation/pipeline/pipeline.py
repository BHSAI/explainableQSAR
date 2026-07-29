"""
Main Pipeline
=============
"""

import multiprocessing
import os
import pickle
import tempfile
import traceback
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from torch.utils.data import TensorDataset

import numpy as np
import pandas as pd
from rdkit import Chem

from config import Config
from featurizers.descriptors import DescriptorGenerator
from pipeline.cross_validation import execute_cv_jobs

multiprocessing.set_start_method("spawn", force=True)


class ToxicityPipeline:
    """
    Main pipeline orchestrator.

    Coordinates data loading, descriptor generation, model training,
    statistical analysis, and visualization.
    """

    def __init__(self, input_file, output_dir):
        """
        Initialize pipeline.

        Args:
            input_file: Path to CSV with SMILES and CLASS columns
            output_dir: Directory for results
        """
        self.input_file = input_file
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup cache directory
        if Config.ENABLE_CACHE:
            cache_dir = self.output_dir / Config.CACHE_DIR
        else:
            cache_dir = None

        # Initialize components
        self.desc_gen = DescriptorGenerator(
            morgan_radius=Config.MORGAN_RADIUS,
            morgan_nbits=Config.MORGAN_NBITS,
            cache_dir=cache_dir,
        )

        print("\nPipeline initialized", flush=True)
        print(f"Input: {input_file}", flush=True)
        print(f"Output: {output_dir}", flush=True)
        print(f"Device: {self.desc_gen.device}\n", flush=True)

    def load_data(self):
        """
        Load and validate data from CSV.

        Returns:
            Tuple of (smiles_list, labels)
        """
        print("=" * 80, flush=True)
        print("STEP 1: Loading Data", flush=True)
        print("=" * 80, flush=True)

        # Load CSV
        df = pd.read_csv(self.input_file)

        # Validate columns
        if "SMILES" not in df.columns or "CLASS" not in df.columns:
            raise ValueError("CSV must have 'SMILES' and 'CLASS' columns")

        # Remove missing values
        df = df.dropna(subset=["SMILES", "CLASS"]).reset_index(drop=True)

        # Validate SMILES
        print("Validating SMILES...", flush=True)
        valid_smiles = []
        valid_labels = []

        for smi, label in zip(df["SMILES"], df["CLASS"]):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                valid_smiles.append(smi)
                valid_labels.append(label)

        print(f"  Total molecules: {len(df)}", flush=True)
        print(f"  Valid molecules: {len(valid_smiles)}", flush=True)
        print(f"  Invalid SMILES: {len(df) - len(valid_smiles)}", flush=True)
        print(f"  Class distribution: {np.bincount(valid_labels)}", flush=True)

        return valid_smiles, np.array(valid_labels)

    def generate_descriptors(self, smiles_list):
        """
        Generate all configured descriptors.

        Args:
            smiles_list: List of SMILES strings

        Returns:
            Dictionary mapping descriptor_name -> scaled_features
        """
        print("\n" + "=" * 80, flush=True)
        print("STEP 2: Generating Descriptors", flush=True)
        print("=" * 80, flush=True)

        available = Config.AVAILABLE_DESCRIPTORS
        descriptors = {}

        for _, desc_types in Config.MODELS:
            for desc_type in desc_types:
                # Skip if not available
                if desc_type not in available:
                    print(f"\nSkipping {desc_type} (not available)", flush=True)
                    continue
                # Skip if already done
                if desc_type in descriptors:
                    continue

                try:
                    print(f"\n{desc_type}:", flush=True)

                    # Generate
                    X = self.desc_gen.generate(desc_type, smiles_list)
                    if hasattr(X, "shape"):
                        print(f"  Shape: {X.shape}", flush=True)
                    else:
                        print(f"  Shape: {len(X)}", flush=True)

                    descriptors[desc_type] = X

                except Exception as e:
                    print(f"  Error: {e}", flush=True)
                    traceback.print_exc()

        return descriptors

    def train_models(self, descriptors, y):
        """
        Train all models on all descriptors with cross-validation.

        Args:
            descriptors: Dictionary of descriptor_name -> features
            y: Labels

        Returns:
            DataFrame with per-fold results
        """
        print("\n" + "=" * 80, flush=True)
        print("STEP 3: Training Models", flush=True)
        print("=" * 80, flush=True)

        all_results = []
        best_hyerparameters = []

        parallel_jobs = [[] for _ in range(len(Config.PARALLEL_MODELS))]

        for model_name, descriptor_names in Config.MODELS:
            # Skip if not available
            if model_name not in Config.AVAILABLE_MODELS:
                print(f"  Skipping {model_name} (not available)", flush=True)
                continue

            for descriptor_name in descriptor_names:
                # Skip if not available
                if descriptor_name not in descriptors:
                    print(f"  Skipping {model_name} - {descriptor_name} (not available)", flush=True)
                    continue

                X = descriptors[descriptor_name]
                for index, parallel_models in Config.PARALLEL_MODELS:
                    if model_name in parallel_models:
                        parallel_jobs[index].append((X, y, model_name, descriptor_name))
                        break

        with tempfile.TemporaryDirectory(prefix=Config.FILENAME_PREFIX, ignore_cleanup_errors=True) as temp_dir:
            if len(parallel_jobs) == 1:
                # if only have cpu or gpu jobs, run them on the main process
                results, hyerparameters = execute_cv_jobs(parallel_jobs[0], self.output_dir, temp_dir)
                all_results.extend(results)
                best_hyerparameters.extend(hyerparameters)
            else:
                # otherwise, use child process for parallel training
                filepaths = []
                for index, parallel_job in enumerate(parallel_jobs[1:]):
                    filepaths.append(os.path.join(temp_dir, f"parallel_jobs_{index}.pkl"))
                    with open(filepaths[-1], "wb") as f:
                        pickle.dump(parallel_job, f)

                with Pool(len(parallel_jobs) - 1) as pool:
                    config_dict = {k: v for k, v in Config.__dict__.items() if not k.startswith("_") and not callable(v)}
                    child_results = pool.starmap_async(execute_cv_jobs, [(filepath, self.output_dir, temp_dir, config_dict) for filepath in filepaths])

                    results, hyerparameters = execute_cv_jobs(parallel_jobs[0], self.output_dir, temp_dir)
                    all_results.extend(results)
                    best_hyerparameters.extend(hyerparameters)

                    for results, hyerparameters in child_results.get():
                        all_results.extend(results)
                        best_hyerparameters.extend(hyerparameters)

        # Create DataFrame
        results_df = pd.DataFrame(all_results)
        hyerparameters_df = pd.DataFrame(best_hyerparameters)

        # Save per-fold results
        results_file = os.path.join(self.output_dir, Config.FILENAME_PREFIX + Config.PER_FOLD_RESULTS_FILENAME)
        results_df.to_csv(results_file, index=False)
        print(f"\nSaved per-fold results: {results_file}", flush=True)

        results_file = os.path.join(self.output_dir, Config.FILENAME_PREFIX + Config.HP_RESULTS_FILENAME)
        hyerparameters_df.to_csv(results_file, index=False)
        print(f"\nSaved hp: {results_file}", flush=True)

        return best_hyerparameters

    def run(self) -> list:
        """
        Run the complete pipeline to get the best hyperparameters.
        """
        # Run pipeline steps
        start_time = datetime.now()

        smiles_list, y = self.load_data()
        descriptors = self.generate_descriptors(smiles_list)
        best_hyerparameters = self.train_models(descriptors, y)

        end_time = datetime.now()
        elapsed = end_time - start_time
        print(f"Total time: {elapsed}", flush=True)

        return best_hyerparameters
