"""
Data Preprocessing Utilities
=============================

Handles molecular standardization, validation, and train/test splitting
using Butina clustering for chemical diversity.

Dependencies:
    - rdkit
    - chembl_structure_pipeline
    - useful_rdkit_utils
"""

import copy
import hashlib
import logging
import os
import pickle
import random
import traceback
import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from chemprop.data import MoleculeDataset
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.SaltRemover import SaltRemover
from rdkit.DataStructs import BulkTanimotoSimilarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import TensorDataset

from pipeline.dataset import GNNDataset
from config import Config

# ChEMBL structure pipeline
try:
    from chembl_structure_pipeline import exclude_flag, standardizer

    CHEMBL_AVAILABLE = True
except ImportError:
    CHEMBL_AVAILABLE = False
    warnings.warn("chembl_structure_pipeline not available. Standardization will be limited.")

# Useful RDKit utilities for Butina clustering
try:
    import useful_rdkit_utils as uru

    BUTINA_AVAILABLE = True
except ImportError:
    BUTINA_AVAILABLE = False
    warnings.warn("useful_rdkit_utils not available. Butina clustering will be disabled.")

warnings.filterwarnings("ignore")


# ============================================================================
# Structure Validation and Standardization
# ============================================================================


def is_valid_structure(smiles: str) -> bool:
    """
    Check if a SMILES string represents a valid, non-excluded chemical structure.

    Args:
        smiles: SMILES string to validate

    Returns:
        True if valid, False otherwise

    Notes:
        Uses ChEMBL exclude_flag to filter problematic structures
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False

        # Use ChEMBL exclusion rules if available
        if CHEMBL_AVAILABLE:
            exclude = exclude_flag.exclude_flag(mol)
            return not exclude
        else:
            # Basic validation without ChEMBL
            return True

    except Exception as e:
        logging.debug(f"Validation error for {smiles}: {e}")
        traceback.print_exc()
        return False


def standardize_and_canonicalize(smiles: str) -> Optional[str]:
    """
    Standardize and canonicalize a SMILES string using ChEMBL pipeline.

    Args:
        smiles: Input SMILES string

    Returns:
        Standardized canonical SMILES, or None if standardization fails

    Process:
        1. Remove salts using ChEMBL get_parent_mol
        2. Remove remaining salts with RDKit SaltRemover
        3. Standardize using ChEMBL standardize_mol
        4. Generate canonical SMILES
    """
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None

        if CHEMBL_AVAILABLE:
            # ChEMBL standardization pipeline
            m_no_salts = standardizer.get_parent_mol(molecule)
            to_standardize = m_no_salts[0]
            remover = SaltRemover()
            stripped = remover.StripMol(to_standardize, dontRemoveEverything=True)
            std_mol = standardizer.standardize_mol(stripped)
            canonical_smiles = Chem.MolToSmiles(std_mol)
        else:
            # Fallback: Basic standardization
            remover = SaltRemover()
            stripped = remover.StripMol(molecule, dontRemoveEverything=True)
            canonical_smiles = Chem.MolToSmiles(stripped)

        return canonical_smiles

    except Exception as e:
        logging.debug(f"Standardization error for {smiles}: {e}")
        traceback.print_exc()
        return None


# ============================================================================
# Duplicate Removal
# ============================================================================


def remove_duplicates(df: pd.DataFrame, smiles_col: str = "SMILES", label_col: str = "CLASS") -> pd.DataFrame:
    """
    Remove duplicate molecules from dataset.

    Args:
        df: Input dataframe
        smiles_col: Name of SMILES column
        label_col: Name of label column

    Returns:
        DataFrame with duplicates removed

    Process:
        1. Remove duplicates with same SMILES and same label
        2. Remove molecules with conflicting labels (keep=False)
    """
    # Remove duplicates with same SMILES and label
    df_no_dup = df.drop_duplicates(subset=[smiles_col, label_col])
    print(f"  After removing same-label duplicates: {len(df_no_dup)}")

    # Remove molecules with conflicting labels
    df_final = df_no_dup.drop_duplicates(subset=[smiles_col], keep=False)
    print(f"  After removing conflicting labels: {len(df_final)}")

    return df_final.reset_index(drop=True)


# ============================================================================
# Butina Clustering
# ============================================================================


def add_butina_clusters(df: pd.DataFrame, smiles_col: str = "SMILES", cluster_col: str = "Butina") -> pd.DataFrame:
    """
    Add Butina cluster assignments to dataframe.

    Args:
        df: Input dataframe with SMILES
        smiles_col: Name of SMILES column
        cluster_col: Name for cluster column

    Returns:
        DataFrame with added cluster column

    Notes:
        Requires useful_rdkit_utils package
        Uses Butina clustering for structural similarity
    """
    if not BUTINA_AVAILABLE:
        raise ImportError("useful_rdkit_utils not available. Install with: pip install useful-rdkit-utils")

    print(f"  Running Butina clustering on {len(df)} molecules...")
    df[cluster_col] = uru.get_butina_clusters(df[smiles_col])

    n_clusters = df[cluster_col].nunique()
    print(f"  Found {n_clusters} Butina clusters")

    return df


# ============================================================================
# Train/Test Splitting by Cluster
# ============================================================================


def split_by_clusters(
    df: pd.DataFrame,
    test_size: float = 0.2,
    cluster_col: str = "Butina",
    tolerance: float = 0.05,
    max_tries: int = 10000,
    random_state: int = 42,
    label_col: str = "CLASS",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train/test by Butina clusters.

    Args:
        df: Input dataframe with cluster assignments
        test_size: Fraction of data for test set (0-1)
        cluster_col: Name of cluster column
        tolerance: Acceptable deviation from target test_size
        max_tries: Maximum attempts to find valid split
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (train_df, test_df)

    Notes:
        Keeps clusters intact (no cluster split across train/test)
        Iteratively selects clusters to match target test size
    """

    random.seed(random_state)
    np.random.seed(random_state)

    # Get cluster sizes
    cluster_counts = df[cluster_col].value_counts()
    cluster_sizes = cluster_counts.to_dict()
    all_clusters = list(cluster_sizes.keys())

    # Calculate target
    total_size = len(df)
    target_test_size = int(total_size * test_size)
    tolerance_abs = int(total_size * tolerance)

    print(f"\n  Target test size: {target_test_size} ± {tolerance_abs}")
    print(f"  Total clusters: {len(all_clusters)}")

    # Try to find valid split
    for attempt in range(max_tries):
        random.shuffle(all_clusters)
        selected_clusters = []
        current_size = 0

        for cluster in all_clusters:
            cluster_size = cluster_sizes[cluster]

            # Check if adding this cluster keeps us within bounds
            if current_size + cluster_size <= target_test_size + tolerance_abs:
                selected_clusters.append(cluster)
                current_size += cluster_size

                # Check if we're within tolerance
                if abs(current_size - target_test_size) <= tolerance_abs:
                    # Success!
                    mask = df[cluster_col].isin(selected_clusters)
                    test_df = df[mask].reset_index(drop=True)
                    train_df = df[~mask].reset_index(drop=True)

                    # Check whether train or test set has all classes
                    if train_df[label_col].nunique() != 2 or test_df[label_col].nunique() != 2:
                        continue
                    # Check whether train or test set is extremely unbalanced in class distribution
                    train_cls_count = train_df["CLASS"].value_counts().values
                    test_cls_count = test_df["CLASS"].value_counts().values

                    # check minor cls ratio
                    minor_cls = 1 if (train_cls_count[0] + test_cls_count[0] > train_cls_count[1] + test_cls_count[1]) else 0
                    minor_ratio = (train_cls_count[minor_cls] + test_cls_count[minor_cls]) / (len(train_df) + len(test_df))
                    if train_cls_count[minor_cls] == 0 or abs(train_cls_count[minor_cls] / len(train_df) - minor_ratio) > minor_ratio * 0.2:
                        continue
                    if test_cls_count[minor_cls] == 0 or abs(test_cls_count[minor_cls] / len(test_df) - minor_ratio) > minor_ratio * 0.2:
                        continue

                    print(f"  Found valid split after {attempt + 1} attempts")
                    print(f"  Test size: {len(test_df)} ({100*len(test_df)/total_size:.1f}%)")
                    print(f"  Train size: {len(train_df)} ({100*len(train_df)/total_size:.1f}%)")

                    return train_df, test_df

    # If no valid split found, use simple approach
    warnings.warn(f"Could not find split within tolerance after {max_tries} attempts. " "Using simple cluster assignment.")

    # Sort clusters by size and assign to test until target reached
    sorted_clusters = sorted(cluster_sizes.items(), key=lambda x: x[1], reverse=True)
    selected_clusters = []
    current_size = 0

    for cluster, size in sorted_clusters:
        if current_size < target_test_size:
            selected_clusters.append(cluster)
            current_size += size

    mask = df[cluster_col].isin(selected_clusters)
    test_df = df[mask].reset_index(drop=True)
    train_df = df[~mask].reset_index(drop=True)

    return train_df, test_df


# ============================================================================
# Tanimoto Similarity Analysis
# ============================================================================


def calculate_train_test_similarity(train_smiles: List[str], test_smiles: List[str], top_n: int = 5) -> np.ndarray:
    """
    Calculate Tanimoto similarities between train and test sets.

    Args:
        train_smiles: List of training SMILES
        test_smiles: List of test SMILES
        top_n: Number of most similar training compounds per test compound

    Returns:
        Array of top-N similarities for all test compounds

    Notes:
        Uses Morgan fingerprints (radius 2, 2048 bits)
        Returns flattened array of all top-N similarities
    """
    print(f"\n  Calculating Tanimoto similarities (top {top_n})...")

    # Generate fingerprints
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    train_mols = [Chem.MolFromSmiles(smi) for smi in train_smiles]
    train_fps = [fp_gen.GetFingerprint(mol) for mol in train_mols if mol is not None]

    test_mols = [Chem.MolFromSmiles(smi) for smi in test_smiles]
    test_fps = [fp_gen.GetFingerprint(mol) for mol in test_mols if mol is not None]

    # Calculate similarities
    result_list = []
    for test_fp in test_fps:
        sim_list = BulkTanimotoSimilarity(test_fp, train_fps)
        sim_array = np.array(sim_list)

        # Get top N
        idx = np.argpartition(sim_array, -top_n)[-top_n:]
        best_n = sim_array[idx]
        result_list.append(best_n)

    similarities = np.array(result_list).flatten()

    print(f"  Mean similarity: {similarities.mean():.3f}")
    print(f"  Median similarity: {np.median(similarities):.3f}")
    print(f"  Max similarity: {similarities.max():.3f}")

    return similarities


# ============================================================================
# Full Preprocessing Pipeline
# ============================================================================


def preprocess_dataset(
    input_df: pd.DataFrame,
    test_size: float = 0.2,
    smiles_col: str = "SMILES",
    label_col: str = "CLASS",
    validate: bool = True,
    standardize: bool = True,
    use_butina: bool = True,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Complete preprocessing pipeline for molecular datasets.

    Args:
        input_df: Raw input dataframe
        test_size: Fraction for test set
        smiles_col: Name of SMILES column
        label_col: Name of label column
        validate: Whether to validate structures
        standardize: Whether to standardize SMILES
        use_butina: Whether to use Butina clustering for split
        random_state: Random seed

    Returns:
        Tuple of (train_df, test_df, stats_dict)

    Pipeline:
        1. Validate structures
        2. Standardize and canonicalize SMILES
        3. Remove duplicates
        4. Butina clustering (if enabled)
        5. Train/test split
        6. Calculate similarities
    """
    print("=" * 80)
    print("MOLECULAR DATA PREPROCESSING PIPELINE")
    print("=" * 80)

    stats = {}
    df = input_df.copy()
    stats["original_size"] = len(df)
    print(f"\nOriginal dataset: {len(df)} molecules")

    # Step 1: Validate structures
    if validate:
        print("\nStep 1: Validating structures...")
        df["is_valid"] = df[smiles_col].apply(is_valid_structure)
        df = df[df["is_valid"]].drop(columns=["is_valid"])
        stats["after_validation"] = len(df)
        print(f"  Valid structures: {len(df)}")

    # Step 2: Standardize SMILES
    if standardize:
        print("\nStep 2: Standardizing SMILES...")
        df[smiles_col] = df[smiles_col].apply(standardize_and_canonicalize)
        df = df.dropna(subset=[smiles_col])
        stats["after_standardization"] = len(df)
        print(f"  After standardization: {len(df)}")

    # Step 3: Remove duplicates
    print("\nStep 3: Removing duplicates...")
    df = remove_duplicates(df, smiles_col, label_col)
    df = df[df[smiles_col] != ""]
    stats["after_deduplication"] = len(df)

    # Step 4: Butina clustering
    if use_butina:
        print("\nStep 4: Butina clustering...")
        df = add_butina_clusters(df, smiles_col)

    # Step 5: Train/test split
    print("\nStep 5: Train/test split...")
    if use_butina and "Butina" in df.columns:
        train_df, test_df = split_by_clusters(
            df,
            test_size=test_size,
            random_state=random_state,
            label_col=label_col,
        )
    else:
        # Simple random split
        train_df, test_df = train_test_split(df, test_size=test_size, stratify=df[label_col], random_state=random_state)
        print("  Using random stratified split")
        print(f"  Test size: {len(test_df)} ({100*len(test_df)/len(df):.1f}%)")
        print(f"  Train size: {len(train_df)} ({100*len(train_df)/len(df):.1f}%)")

    # Report class distributions
    print("\nClass distribution:")
    print(f"  Train: {dict(train_df[label_col].value_counts())}")
    print(f"  Test: {dict(test_df[label_col].value_counts())}")

    # Step 6: Calculate similarities
    print("\nStep 6: Analyzing train/test similarity...")
    similarities = calculate_train_test_similarity(train_df[smiles_col].tolist(), test_df[smiles_col].tolist(), top_n=5)

    stats["train_size"] = len(train_df)
    stats["test_size"] = len(test_df)
    stats["mean_similarity"] = float(similarities.mean())
    stats["median_similarity"] = float(np.median(similarities))

    print("\n" + "=" * 80)
    print("PREPROCESSING COMPLETED")
    print("=" * 80)
    print(f"Final train size: {len(train_df)}")
    print(f"Final test size: {len(test_df)}")
    print(f"Mean Tanimoto similarity: {similarities.mean():.3f}")

    return train_df, test_df, stats


# ============================================================================
# Convenience Functions
# ============================================================================


def get_preprocessing_statistics(stats: dict) -> pd.DataFrame:
    """Convert stats dictionary to DataFrame for reporting."""
    return pd.DataFrame([stats]).T.rename(columns={0: "Value"})


def runtime_cache(cache_path, runtime_hash, cache_data):
    with open(os.path.join(cache_path, runtime_hash + ".pkl"), "wb") as f:
        pickle.dump(cache_data, f)


def runtime_load(
    fold_index,
    cache_path,
    descriptor_name,
    random_state,
    need_val,
    output_dir,
    is_dnn,
):
    runtime_str = ",".join([str(fold_index), descriptor_name, str(random_state), str(need_val), str(output_dir), str(is_dnn)])
    hash_obj = hashlib.md5(runtime_str.encode())
    runtime_hash = hash_obj.hexdigest()

    if not os.path.isfile(os.path.join(cache_path, runtime_hash + ".pkl")):
        return runtime_hash

    try:
        with open(os.path.join(cache_path, runtime_hash + ".pkl"), "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(e)
        return runtime_hash


def runtime_preprocess(
    fold_index,
    cache_path,
    descriptor_name: str,
    X_train,
    X_test,
    y_train=None,
    random_state: int = Config.RANDOM_STATE,
    need_val=False,
    output_dir=None,
    model_name="",
    is_final_model=False,
):
    X_val = None
    scaler = None
    y_val = None

    print("Runtime preprocessing...", flush=True)

    if descriptor_name.lower() not in {"mordred", "torch_geometric", "chemprop"} and not need_val:
        return X_train, X_val, X_test, scaler, y_train, y_val

    # try load from cache
    load_results = runtime_load(
        fold_index,
        cache_path,
        descriptor_name,
        random_state,
        need_val,
        output_dir,
        model_name.lower() == "dnn",
    )
    if not isinstance(load_results, str):
        return load_results

    if descriptor_name.lower() in {"torch_geometric", "chemprop"}:
        orignal_y_train = y_train
        graph_train, graph_val, graph_test, scaler, y_train, y_val = _runtime_preprocess(
            descriptor_name,
            X_train.graphs,
            X_test.graphs,
            orignal_y_train,
            random_state,
            need_val,
            output_dir,
            is_final_model,
        )
        descriptor_train = {}
        descriptor_val = {}
        descriptor_test = {}
        for d_name in X_train.descriptors:
            d_train, d_val, d_test, *_ = _runtime_preprocess(
                d_name,
                X_train.descriptors[d_name],
                X_test.descriptors[d_name],
                orignal_y_train,
                random_state,
                need_val,
                output_dir,
                is_final_model,
            )
            descriptor_train[d_name] = torch.from_numpy(d_train).to(dtype=torch.float)
            descriptor_val[d_name] = torch.from_numpy(d_val).to(dtype=torch.float)
            descriptor_test[d_name] = torch.from_numpy(d_test).to(dtype=torch.float)
        X_train = GNNDataset(graph_train, descriptor_train)
        X_val = GNNDataset(graph_val, descriptor_val)
        X_test = GNNDataset(graph_test, descriptor_test)
    else:
        X_train, X_val, X_test, scaler, y_train, y_val = _runtime_preprocess(
            descriptor_name,
            X_train,
            X_test,
            y_train,
            random_state,
            need_val,
            output_dir,
            is_final_model,
        )

    if model_name.lower() == "dnn":
        # convert to torch dataset
        X_train = TensorDataset(torch.from_numpy(X_train).to(dtype=torch.float), torch.from_numpy(y_train))
        X_val = TensorDataset(torch.from_numpy(X_val).to(dtype=torch.float), torch.from_numpy(y_val))
        X_test = TensorDataset(torch.from_numpy(X_test).to(dtype=torch.float))

    # save to cache
    runtime_cache(cache_path, load_results, [X_train, X_val, X_test, scaler, y_train, y_val])

    return X_train, X_val, X_test, scaler, y_train, y_val


def _runtime_preprocess(
    descriptor_name,
    X_train,
    X_test,
    y_train,
    random_state,
    need_val,
    output_dir,
    is_final_model,
):
    X_val = None
    scaler = None
    y_val = None
    match descriptor_name.lower():
        case "mordred":
            X_train, columns_to_keep = mordred_feature_selection(X_train)
            X_test, _ = mordred_feature_selection(X_test, columns_to_keep=columns_to_keep)
            if output_dir is not None:
                with open(os.path.join(output_dir, ("final_" if is_final_model else "") + "columns_to_keep.pkl"), "wb") as f:
                    pickle.dump(columns_to_keep, f)

            print(f"    Using MinMaxScaler for {descriptor_name}", flush=True)
            scaler = MinMaxScaler()
            if need_val:
                X_train, X_val, y_train, y_val = train_test_split(
                    X_train,
                    y_train,
                    test_size=Config.EARLY_STOP_VAL_SIZE,
                    random_state=random_state,
                    stratify=y_train,
                )
                X_train = scaler.fit_transform(X_train)
                X_val = scaler.transform(X_val)
            else:
                X_train = scaler.fit_transform(X_train)

            if output_dir is not None:
                with open(os.path.join(output_dir, ("final_" if is_final_model else "") + "MinMaxScaler.pkl"), "wb") as f:
                    pickle.dump(scaler, f)
            X_test = scaler.transform(X_test)

        case "torch_geometric":
            print(f"    Using StandardScaler for {descriptor_name}", flush=True)
            X_train, X_val, y_train, y_val = train_test_split(
                X_train,
                y_train,
                test_size=Config.EARLY_STOP_VAL_SIZE,
                random_state=random_state,
                stratify=y_train,
            )
            # avoid preprocess changing the original data
            X_train = [copy.deepcopy(data) for data in X_train]
            X_val = [copy.deepcopy(data) for data in X_val]
            X_test = [copy.deepcopy(data) for data in X_test]
            # scaling
            scaler = StandardScaler()
            scaler.fit(np.concatenate([data.x for data in X_train]))
            if output_dir is not None:
                with open(os.path.join(output_dir, ("final_" if is_final_model else "") + "StandardScaler.pkl"), "wb") as f:
                    pickle.dump(scaler, f)
            for data in X_train:
                data.x = torch.from_numpy(scaler.transform(data.x.numpy())).to(torch.float32)
            for data in X_val:
                data.x = torch.from_numpy(scaler.transform(data.x.numpy())).to(torch.float32)
            for data in X_test:
                data.x = torch.from_numpy(scaler.transform(data.x.numpy())).to(torch.float32)
            # merge y into molecular data
            for data, y in zip(X_train, y_train):
                data.y = y
            for data, y in zip(X_val, y_val):
                data.y = y

        case "chemprop":
            X_train, X_val, y_train, y_val = train_test_split(
                X_train,
                y_train,
                test_size=Config.EARLY_STOP_VAL_SIZE,
                random_state=random_state,
                stratify=y_train,
            )
            # avoid preprocess changing the original data
            featurizer = SimpleMoleculeMolGraphFeaturizer()
            X_train = MoleculeDataset(copy.deepcopy(X_train), featurizer)
            X_train.cache = True
            X_val = MoleculeDataset(copy.deepcopy(X_val), featurizer)
            X_val.cache = True
            X_test = MoleculeDataset(copy.deepcopy(X_test), featurizer)
            X_test.cache = True
            # merge y into molecular data
            X_train.Y = y_train
            X_val.Y = y_val

        case "chemberta_peft":
            X_train, X_val, y_train, y_val = train_test_split(
                X_train,
                y_train,
                test_size=Config.EARLY_STOP_VAL_SIZE,
                random_state=random_state,
                stratify=y_train,
            )

            X_train = TensorDataset(*(torch.stack(t) for t in zip(*X_train)), torch.from_numpy(y_train))
            X_val = TensorDataset(*(torch.stack(t) for t in zip(*X_val)), torch.from_numpy(y_val))

        case _:
            print(f"    No scaling for {descriptor_name} (already normalized)", flush=True)
            if need_val:
                X_train, X_val, y_train, y_val = train_test_split(
                    X_train,
                    y_train,
                    test_size=Config.EARLY_STOP_VAL_SIZE,
                    random_state=random_state,
                    stratify=y_train,
                )

    return X_train, X_val, X_test, scaler, y_train, y_val


def mordred_feature_selection(X: np.ndarray, columns_to_keep: list[str] = None) -> tuple[np.ndarray, list[str]]:
    """
    Perform feature selection in mordred fingerprint

    Args:
        X (np.ndarray): mordred fingerprints
        columns_to_keep (list[str], optional): A list of column names to keep. Defaults to None.

    Returns:
        tuple[np.ndarray, list[str]]: mordred fingerprints and a list of column names to keep
    """
    print("    Cleaning Mordred descriptors...", flush=True)
    desc_df = pd.DataFrame(X).convert_dtypes()
    original_n = desc_df.shape[1]

    if columns_to_keep is None:
        # Replace inf with NaN, Drop columns with any NaN, and Keep only numeric columns
        bool_cols = desc_df.select_dtypes(include=["bool"]).columns
        desc_df[bool_cols] = desc_df[bool_cols].astype(int)
        desc_df = desc_df.select_dtypes(include=[np.number])
        desc_df = desc_df.astype(np.float32)

        desc_df = desc_df.replace([np.inf, -np.inf], np.nan).dropna(axis=1)

        # Remove low variance columns
        variances = desc_df.var()
        desc_df = desc_df.drop(columns=variances[variances <= 0.01].index)

        # Remove highly correlated columns
        corr = desc_df.corr(method="spearman").abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        desc_df = desc_df.drop(columns=[col for col in upper.columns if (upper[col] > 0.95).any()])
        columns_to_keep = desc_df.columns
    else:
        desc_df = desc_df.reindex(columns=columns_to_keep)

        # Replace inf and nan with 0
        desc_df = desc_df.astype(np.float32)
        desc_df = desc_df.replace([np.inf, -np.inf], np.nan).fillna(0)

    print(f"    Kept {desc_df.shape[1]} / {original_n} descriptors", flush=True)

    return desc_df.values, columns_to_keep
