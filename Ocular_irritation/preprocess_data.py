#!/usr/bin/env python
"""
Molecular Data Preprocessing Script
====================================

Prepares molecular toxicity datasets for machine learning:
1. Validates SMILES structures
2. Standardizes and canonicalizes using ChEMBL pipeline
3. Removes duplicates and conflicting labels
4. Performs Butina clustering for structural diversity
5. Creates train/test split maintaining cluster integrity
6. Analyzes train/test similarity with Tanimoto coefficients

Usage:
    python preprocess_data.py --input raw_data.csv --output-dir preprocessed/
    
    python preprocess_data.py \\
        --input raw_data.csv \\
        --output-dir preprocessed/ \\
        --test-size 0.25 \\
        --no-butina
"""

import argparse
import json
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from pipeline.preprocess import BUTINA_AVAILABLE, CHEMBL_AVAILABLE, calculate_train_test_similarity, get_preprocessing_statistics, preprocess_dataset
from utils.plot import plot_class_distribution, plot_similarity_distribution

warnings.filterwarnings("ignore")


# ============================================================================
# Main Pipeline
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess molecular toxicity data for ML pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic preprocessing with Butina clustering
    python preprocess_data.py --input raw_data.csv --output-dir preprocessed/
    
    # Custom test size and random seed
    python preprocess_data.py \\
        --input raw_data.csv \\
        --output-dir preprocessed/ \\
        --test-size 0.25 \\
        --random-state 123
    
    # Skip Butina clustering (faster, less rigorous)
    python preprocess_data.py \\
        --input raw_data.csv \\
        --output-dir preprocessed/ \\
        --no-butina
    
    # Skip validation and standardization (if already done)
    python preprocess_data.py \\
        --input raw_data.csv \\
        --output-dir preprocessed/ \\
        --no-validate \\
        --no-standardize

Input CSV format:
    SMILES,CLASS
    CCO,0
    CC(=O)O,1
    ...

Output files:
    preprocessed/
    ├── train_df.csv              # Training data
    ├── test_df.csv               # Test data
    ├── preprocessing_stats.json  # Statistics
    ├── preprocessing_stats.csv   # Statistics (readable)
    ├── similarity_distribution.png
    └── class_distribution.png
        """,
    )

    # Required arguments
    parser.add_argument("--input", "-i", required=True, help="Input CSV file with SMILES and CLASS columns")
    parser.add_argument("--output-dir", "-o", default="preprocessed", help="Output directory for processed files (default: preprocessed)")

    # Optional parameters
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of data for test set (default: 0.2)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility (default: 42)")

    # Column names
    parser.add_argument("--smiles-col", default="SMILES", help="Name of SMILES column (default: SMILES)")
    parser.add_argument("--label-col", default="CLASS", help="Name of label column (default: CLASS)")

    # Pipeline options
    parser.add_argument("--no-validate", action="store_true", help="Skip structure validation")
    parser.add_argument("--no-standardize", action="store_true", help="Skip SMILES standardization")
    parser.add_argument("--no-butina", action="store_true", help="Skip Butina clustering (use random split)")
    parser.add_argument("--no-plots", action="store_true", help="Skip visualization generation")

    args = parser.parse_args()

    start_time = datetime.now()

    print("\n" + "=" * 80)
    print("MOLECULAR DATA PREPROCESSING")
    print("=" * 80)
    print(f"Started: {start_time:%Y-%m-%d %H:%M:%S}")
    print(f"Input: {args.input}")
    print(f"Output: {args.output_dir}")

    # Check dependencies
    if not args.no_standardize and not CHEMBL_AVAILABLE:
        print("\n⚠️  WARNING: chembl_structure_pipeline not available")
        print("   Standardization will be limited. Install with:")
        print("   pip install chembl_structure_pipeline")

    if not args.no_butina and not BUTINA_AVAILABLE:
        print("\n⚠️  WARNING: useful_rdkit_utils not available")
        print("   Butina clustering disabled. Install with:")
        print("   pip install useful-rdkit-utils")
        args.no_butina = True

    try:
        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load data
        print(f"\nLoading data from {args.input}...")
        df = pd.read_csv(args.input)

        # Validate columns
        if args.smiles_col not in df.columns:
            raise ValueError(f"Column '{args.smiles_col}' not found. Available: {df.columns.tolist()}")
        if args.label_col not in df.columns:
            raise ValueError(f"Column '{args.label_col}' not found. Available: {df.columns.tolist()}")

        df.rename(columns={args.smiles_col: "SMILES"}, inplace=True)
        df.rename(columns={args.label_col: "CLASS"}, inplace=True)
        args.smiles_col = "SMILES"
        args.label_col = "CLASS"

        print(f"  Loaded {len(df)} molecules")
        print(f"  Columns: {df.columns.tolist()}")

        # Run preprocessing
        train_df, test_df, stats = preprocess_dataset(
            df,
            test_size=args.test_size,
            smiles_col=args.smiles_col,
            label_col=args.label_col,
            validate=not args.no_validate,
            standardize=not args.no_standardize,
            use_butina=not args.no_butina,
            random_state=args.random_state,
        )

        # Save datasets
        print("\n" + "=" * 80)
        print("SAVING RESULTS")
        print("=" * 80)

        train_file = output_dir / "train_df.csv"
        test_file = output_dir / "test_df.csv"

        train_df.to_csv(train_file, index=False)
        test_df.to_csv(test_file, index=False)

        print(f"\n✓ Saved training data: {train_file}")
        print(f"  Shape: {train_df.shape}")
        print(f"✓ Saved test data: {test_file}")
        print(f"  Shape: {test_df.shape}")

        # Save statistics
        stats_json = output_dir / "preprocessing_stats.json"
        with open(stats_json, "w") as f:
            json.dump(stats, f, indent=2)
        print(f"\n✓ Saved statistics: {stats_json.name}")

        stats_df = get_preprocessing_statistics(stats)
        stats_csv = output_dir / "preprocessing_stats.csv"
        stats_df.to_csv(stats_csv)
        print(f"✓ Saved statistics table: {stats_csv.name}")

        # Generate visualizations
        if not args.no_plots:
            print("\n" + "=" * 80)
            print("GENERATING VISUALIZATIONS")
            print("=" * 80)

            # Similarity distribution
            similarities = calculate_train_test_similarity(
                train_df[args.smiles_col].tolist(),
                test_df[args.smiles_col].tolist(),
                top_n=5,
            )

            sim_plot = output_dir / "similarity_distribution.png"
            plot_similarity_distribution(similarities, sim_plot)

            # Class distribution
            class_plot = output_dir / "class_distribution.png"
            plot_class_distribution(train_df, test_df, class_plot, args.label_col)

        # Summary
        end_time = datetime.now()
        duration = end_time - start_time

        print("\n" + "=" * 80)
        print("PREPROCESSING COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"Duration: {duration}")
        print(f"\nOutput directory: {args.output_dir}")
        print("  Files created:")
        print(f"    - train_df.csv ({len(train_df)} molecules)")
        print(f"    - test_df.csv ({len(test_df)} molecules)")
        print("    - preprocessing_stats.json")
        print("    - preprocessing_stats.csv")
        if not args.no_plots:
            print("    - similarity_distribution.png")
            print("    - class_distribution.png")

        print("\nNext step:")
        print("  python pipeline.py --input {train_file} --output cv_results/")

    except Exception as e:
        print(f"\n{'='*80}")
        print(f"❌ ERROR: {e}")
        print(f"{'='*80}")

        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
