"""
Cross Validation
===============
"""

import copy
import json
import os
import pickle
import traceback
from multiprocessing import Pool
from pathlib import Path

import torch
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import TensorDataset

from config import Config
from models.hyperparameters import HyperparameterFactory
from models.model_factory import ModelFactory
from pipeline.dataset import GNNDataset

# ============================================================================
# Cross-Validation Trainer
# ============================================================================


def execute_cv_jobs(jobs, output_dir, temp_dir, config_from_main=None):
    # if is a child process, load information from pickled file and update the Config
    if isinstance(jobs, str):
        with open(jobs, "rb") as f:
            jobs = pickle.load(f)
        for k, v in config_from_main.items():
            setattr(Config, k, v)

    job_results = []
    best_hyerparameters = []

    model_names = set(model_name for _, _, model_name, _ in jobs)

    runtime_cache_dir = Path(os.path.join(output_dir, "runtime_cache"))
    runtime_cache_dir.mkdir(parents=True, exist_ok=True)

    for X, y, model_name, descriptor_name in jobs:
        prior_hp = None
        if model_name.startswith("LightGBM") and model_name != "LightGBM[default_loss]" and not Config.TRAIN_CUSTOM_LOSS_MODEL_FROM_SCRATCH:
            try:
                with open(os.path.join(output_dir, f"lightgbm_{descriptor_name}.pkl"), "rb") as f:
                    prior_hp = pickle.load(f)
            except Exception as e:
                print(e)
            num_samples = Config.CUSTOM_LOSS_MODEL_EPOCH

        default_hp = HyperparameterFactory.get_default_hp(model_name, hyperparameters=prior_hp)

        if not Config.ENABLE_HPO:
            results = run_cv(
                None,
                temp_dir,
                default_hp,
                X,
                y,
                model_name,
                descriptor_name,
                {},
                runtime_cache_dir,
                is_hpo=False,
            )
            best_hyerparameters.append(
                {
                    "model_name": model_name,
                    "descriptor_name": descriptor_name,
                    "hyerparameters": default_hp,
                }
            )
        else:
            print(f"\nStarting tuning for {descriptor_name}, {model_name}...", flush=True)

            num_samples = Config.MAX_NUM_TRIALS
            suggest_func = HyperparameterFactory.get_suggest_func(model_name)

            if "peft" in model_name.lower():
                num_samples = Config.MAX_PEFT_NUM_TRIALS

            searched_space = {}
            study = optuna.create_study(
                study_name=f"{model_name}_{descriptor_name}",
                direction="maximize",
                sampler=TPESampler(
                    seed=Config.RANDOM_STATE,
                    n_startup_trials=5,
                ),
                storage=JournalStorage(
                    JournalFileBackend(
                        file_path=os.path.join(output_dir, f"{model_name}_{descriptor_name}.log"),
                    )
                ),
                load_if_exists=True,
            )
            if num_samples != 0:
                study.enqueue_trial(default_hp, skip_if_exists=True)
            study.optimize(
                lambda trial: run_cv(
                    trial,
                    temp_dir,
                    suggest_func(trial, hyperparameters=prior_hp) if prior_hp is not None else suggest_func(trial),
                    X,
                    y,
                    model_name,
                    descriptor_name,
                    searched_space,
                    runtime_cache_dir,
                    is_hpo=True,
                    config_from_main=config_from_main,
                ),
                n_trials=num_samples,
                timeout=Config.HPO_TIME_BUDGET,
                catch=(Exception,),
            )

            results = [trial.user_attrs["result"] if trial.state == optuna.trial.TrialState.COMPLETE else {} for trial in study.trials]

            best_hyerparameters.append(
                {
                    "model_name": model_name,
                    "descriptor_name": descriptor_name,
                    "hyerparameters": study.best_trial.user_attrs["result"]["config"],
                }
            )

            # run repeated CV if using single-pass CV during HPO
            if Config.N_REPEATS != Config.HPO_CV_REPEATS:
                results.extend(
                    run_cv(
                        None,
                        temp_dir,
                        study.best_trial.user_attrs["result"]["config"],
                        X,
                        y,
                        model_name,
                        descriptor_name,
                        {},
                        runtime_cache_dir,
                        is_hpo=False,
                    )
                )

            if model_name == "LightGBM[default_loss]" and not Config.TRAIN_CUSTOM_LOSS_MODEL_FROM_SCRATCH:
                # save the lightgbm best hp
                with open(os.path.join(output_dir, f"lightgbm_{descriptor_name}.pkl"), "wb") as f:
                    pickle.dump(study.best_trial.user_attrs["result"]["config"], f)

        job_results.extend(results)

        # Save per-fold results
        results_file = os.path.join(output_dir, Config.FILENAME_PREFIX + ",".join(model_names) + "-" + Config.PER_FOLD_RESULTS_FILENAME)
        try:
            results_df = pd.DataFrame(job_results)
            results_df.to_csv(results_file, index=False)
        except Exception as e:
            print(e)
            with open(results_file, "wb") as f:
                pickle.dump(job_results, f)

        results_file = os.path.join(output_dir, Config.FILENAME_PREFIX + ",".join(model_names) + "-" + Config.HP_RESULTS_FILENAME)
        try:
            hyerparameters_df = pd.DataFrame(best_hyerparameters)
            hyerparameters_df.to_csv(results_file, index=False)
        except Exception as e:
            print(e)
            with open(results_file, "wb") as f:
                pickle.dump(best_hyerparameters, f)

    return job_results, best_hyerparameters


def run_cv(
    trial,
    temp_dir,
    hpo_config,
    X,
    y,
    model_name,
    descriptor_name,
    searched_space,
    runtime_cache_dir,
    is_hpo=False,
    config_from_main=None,
):
    """
    Run repeated stratified K-fold CV.

    Args:
        X: Feature matrix
        y: Labels
        model_name: Name of model to train
        descriptor_name: Name of descriptor (for recording)

    Returns:
        List of dictionaries with per-fold results
    """
    # if already checked, return the result directly
    if json.dumps(hpo_config, sort_keys=True) in searched_space:
        trial_result = copy.deepcopy(searched_space[json.dumps(hpo_config, sort_keys=True)])

        if trial is None:
            return [trial_result]
        else:
            trial.set_user_attr("result", trial_result)
            return trial_result["hpo_metrics"]

    # if in the child process, set the Config
    if config_from_main is not None:
        for k, v in config_from_main.items():
            setattr(Config, k, v)

    # only use cuML when needed to reduce overhead
    if Config.USE_CUML and model_name in Config.CUML_MODELS and Config.DEVICE != "cpu":
        import cuml

        cuml.accel.install()

    cv_results = []

    n_repeats = Config.HPO_CV_REPEATS if is_hpo else Config.N_REPEATS
    for repeat_index in range(n_repeats):
        random_seed = Config.RANDOM_STATE + repeat_index
        skf = StratifiedKFold(n_splits=Config.N_FOLDS, shuffle=True, random_state=random_seed)

        num_parallel_cv_jobs = Config.PARALLEL_CV.get(model_name, -1)
        if num_parallel_cv_jobs > 1:
            # if parallel, pass the config to child process
            config_from_main = {k: v for k, v in Config.__dict__.items() if not k.startswith("_") and not callable(v)}

            # pickle the info that needs to be passed to child process
            filepaths = []
            data_filepath = os.path.join(
                temp_dir,
                f"{model_name}_{descriptor_name}_{random_seed}.pkl",
            )
            if not os.path.isfile(data_filepath):
                with open(data_filepath, "wb") as f:
                    pickle.dump((X, y), f)

            for fold_index, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                filepaths.append(
                    os.path.join(
                        temp_dir,
                        f"{model_name}_{descriptor_name}_{random_seed}_{fold_index}.pkl",
                    )
                )
                if not os.path.isfile(filepaths[-1]):
                    with open(filepaths[-1], "wb") as f:
                        pickle.dump(
                            (
                                model_name,
                                descriptor_name,
                                random_seed,
                                runtime_cache_dir,
                                repeat_index,
                                fold_index,
                                train_idx,
                                val_idx,
                                data_filepath,
                            ),
                            f,
                        )

            # cache the torch compile
            artifacts = None
            if model_name.lower() in {"gcn", "gat", "gin", "dmpnn", "dnn"}:
                ModelFactory.create(
                    model_name,
                    hpo_config,
                    descriptor_name,
                    random_state=random_seed,
                )
                artifacts = torch.compiler.save_cache_artifacts()

            # start the child process and append the results
            with Pool(num_parallel_cv_jobs) as pool:
                for result in pool.imap_unordered(evaluate_model, [(fpath, hpo_config, config_from_main, artifacts) for fpath in filepaths]):
                    if result is not None:
                        cv_results.append(result)
        else:
            # if not parallel, use for loop
            for fold_index, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                if isinstance(X, GNNDataset):
                    X_train, X_test = X.select(train_idx), X.select(val_idx)
                elif isinstance(X, TensorDataset):
                    X_train, X_test = TensorDataset(*X[train_idx]), TensorDataset(*X[val_idx])
                else:
                    X_train, X_test = X[train_idx], X[val_idx]
                y_train, y_test = y[train_idx], y[val_idx]

                result = evaluate_model(
                    (
                        (
                            model_name,
                            descriptor_name,
                            random_seed,
                            runtime_cache_dir,
                            repeat_index,
                            fold_index,
                            X_train,
                            X_test,
                            y_train,
                            y_test,
                        ),
                        hpo_config,
                        config_from_main,
                        None,
                    )
                )
                if result is not None:
                    cv_results.append(result)

        print(f"Trained {model_name} with {descriptor_name}...\n", flush=True)

    trial_result = {
        "config": hpo_config,
        "model_name": model_name,
        "descriptor_name": descriptor_name,
        "cv_results": cv_results,
        "hpo_metrics": sum(result.get(Config.HPO_METRIC, 0) for result in cv_results if result) / len(cv_results) if cv_results else 0,
    }
    searched_space[json.dumps(hpo_config, sort_keys=True)] = copy.deepcopy(trial_result)

    if trial is None:
        return [trial_result]
    else:
        trial.set_user_attr("result", trial_result)
        return trial_result["hpo_metrics"]


def evaluate_model(info: tuple) -> dict | None:
    # parse the input and load from pickled file if necessary
    model_info, hpo_config, config_from_main, artifacts = info
    if isinstance(model_info, tuple):
        model_name, descriptor_name, random_seed, runtime_cache_dir, repeat_index, fold_index, X_train, X_test, y_train, y_test = model_info
    else:
        # parallel job

        # update the Config in the current process
        for k, v in config_from_main.items():
            setattr(Config, k, v)

        # load from the pickled file
        with open(model_info, "rb") as f:
            model_name, descriptor_name, random_seed, runtime_cache_dir, repeat_index, fold_index, train_idx, val_idx, data_filepath = pickle.load(f)

        with open(data_filepath, "rb") as f:
            X, y = pickle.load(f)

        if isinstance(X, GNNDataset):
            X_train, X_test = X.select(train_idx), X.select(val_idx)
        elif isinstance(X, TensorDataset):
            X_train, X_test = TensorDataset(*X[train_idx]), TensorDataset(*X[val_idx])
        else:
            X_train, X_test = X[train_idx], X[val_idx]
        y_train, y_test = y[train_idx], y[val_idx]

    print(f"\n[{descriptor_name}, {model_name}]: repeat {repeat_index}, fold {fold_index} with hyperparameters {hpo_config}", flush=True)

    if artifacts is not None:
        torch.compiler.load_cache_artifacts(artifacts)

    # Train and evaluate
    try:
        model = ModelFactory.create(
            model_name,
            hpo_config,
            descriptor_name,
            random_state=random_seed,
        )

        # Metrics
        metrics = ModelFactory.train_and_evaluate(
            fold_index,
            runtime_cache_dir,
            model,
            model_name,
            descriptor_name,
            X_train,
            X_test,
            y_train,
            y_test,
            random_seed,
        )

        return {
            "Descriptor": descriptor_name,
            "Model": model_name,
            "Repeat": repeat_index + 1,
            "Fold": fold_index + 1,
            "Hyperparameters": hpo_config,
            **metrics,
        }

    except Exception as e:
        print(f"      Error in fold {fold_index+1}: {e}", flush=True)
        traceback.print_exc()
        return {
            "Descriptor": descriptor_name,
            "Model": model_name,
            "Repeat": repeat_index + 1,
            "Fold": fold_index + 1,
            "Hyperparameters": hpo_config,
        }
