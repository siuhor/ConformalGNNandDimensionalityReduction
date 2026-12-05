import os

import pandas as pd
import torch
from dotenv import load_dotenv

from conformal_prediction.full_conformal_prediction import FullConformalPrediction
from conformal_prediction.nonconformal_scores import (
    AdaptivePredictionSets,
    DiffusedAdaptivePredictionSets,
    RegularizedAdaptivePredictionSets,
    ThresholdPredictionSets,
)
from conformal_prediction.split_conformal_prediction import SplitConformalPrediction
from models.model_classes import GCN
from resources.dataset_helpers import load_dataset, split_calib_data_random, split_data
from resources.evaluation_helpers import evaluation, get_aggregated_metrics_df

load_dotenv()


def _read_float_list(name, default):
    value = os.environ.get(name)
    return tuple(float(item) for item in value.split(',')) if value else default


def _read_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    if value.upper() not in {'TRUE', 'FALSE'}:
        raise ValueError(f'{name} must be TRUE or FALSE, got {value}')
    return value.upper() == 'TRUE'


def _read_int_list(name, default):
    value = os.environ.get(name)
    return tuple(int(item) for item in value.split(',')) if value else default


CALIBRATION_RATIOS = _read_float_list('CALIBRATION_RATIOS', (0.05, 0.1, 0.3, 0.5))
FEATURE_DIMS = _read_int_list('FEATURE_DIMS', (8, 16, 32, 128))
ALPHA_LIST = [0.05, 0.1, 0.15, 0.2]
EPOCHS = 200
N_RUNS = int(os.environ["N_RUNS"])
DATASET_NAME = os.environ["DATASET_NAME"]
TRAIN_RATIO = float(os.environ["TRAIN_RATIO"])
VALIDATION_RATIO = float(os.environ.get("VALIDATION_RATIO", 0.1))
TEST_RATIO = float(os.environ["TEST_RATIO"])
SAVE_MODELS = _read_bool('SAVE_MODELS')
NORMALIZE_FEATURES = _read_bool('NORMALIZE_FEATURES', True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset = None
data = None
feature_dim = None
pca_explained_variance_ratio = None
model_name = GCN.__name__
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))
RESULTS_FOLDERNAME = os.environ.get('RESULTS_FOLDERNAME', 'resultsPCA')
results_dir = os.path.join(project_root, RESULTS_FOLDERNAME)


def create_scores_dict():
    return {
        "TPS": ThresholdPredictionSets(),
        "APS": AdaptivePredictionSets(),
        "RAPS": RegularizedAdaptivePredictionSets(lam_reg=0.05, k_reg=2),
        "DAPS": DiffusedAdaptivePredictionSets(
            neigh_coef=0.6,
            edge_index=data.edge_index,
            n_vertices=data.x.shape[0],
            NonconformalScore=AdaptivePredictionSets(),
        ),
    }


def load_feature_dimension(pca_components):
    global dataset, data, feature_dim, pca_explained_variance_ratio
    dataset, data = load_dataset(
        dataset_name=DATASET_NAME,
        pca_components=pca_components,
        normalize_features=NORMALIZE_FEATURES,
    )
    data.to(device)
    feature_dim = data.num_features
    pca_explained_variance_ratio = data.pca_explained_variance_ratio.detach().cpu()


def save_explained_variance(explained_variance_records, feature_dimension):
    csv_dir = os.path.join(results_dir, "csv")
    os.makedirs(csv_dir, exist_ok=True)
    filename = os.path.join(
        csv_dir,
        f"{DATASET_NAME}_{model_name}_features{feature_dimension}_"
        "pca_explained_variance.csv",
    )
    pd.DataFrame(explained_variance_records).to_csv(filename, index=False)


def run_sweep_value(calibration_ratio):
    metrics_df_scp = []
    metrics_df_fcp = []
    data_split_dict = []
    scores_dict = create_scores_dict()
    calibration_label = int(calibration_ratio * 100)

    for iteration in range(N_RUNS):
        print(f"################################### Iteration {iteration} ###################################")
        n_train = int(TRAIN_RATIO * data.num_nodes)
        n_test = round(TEST_RATIO * data.num_nodes)
        n_calib = round(calibration_ratio * data.num_nodes)
        data_split = split_data(
            data, train_ratio=TRAIN_RATIO, val_ratio=VALIDATION_RATIO
        )
        split = split_calib_data_random(
            data_split,
            calib_ratio=calibration_ratio,
            idx_name="test_idx",
            calib_size=n_calib,
            test_size=n_test,
        )
        data_split_dict.append({key: ", ".join(map(str, values)) for key, values in split.items()})

        evaluation_scp = {
            alpha: evaluation(model_name, DATASET_NAME, scores_dict, alpha, "SCP", iteration)
            for alpha in ALPHA_LIST
        }
        evaluation_fcp = {
            alpha: evaluation(model_name, DATASET_NAME, scores_dict, alpha, "FCP", iteration)
            for alpha in ALPHA_LIST
        }
        model = GCN(
            in_channels=data.num_features,
            hidden_channels=16,
            out_channels=dataset.num_classes,
        )
        save_dir = None
        if SAVE_MODELS:
            trained_models_dir = os.path.join(results_dir, "trained_models")
            os.makedirs(trained_models_dir, exist_ok=True)
            save_dir = os.path.join(
                trained_models_dir,
                f"{DATASET_NAME}_{model_name}_train{int(TRAIN_RATIO * 100)}pct_"
                f"features{feature_dim}_calib{calibration_label}pct_run{iteration}",
            )

        print("################################### Split Conformal Prediction")
        scp = SplitConformalPrediction(data, model, split, device)
        _, test_acc, train_acc, val_acc, runtime_scp = scp.train_model(
            EPOCHS, torch.nn.CrossEntropyLoss(), torch.optim.Adam,
            dict(lr=0.01, weight_decay=5e-4), save_dir=save_dir,
        )
        prediction_sets_scp, qhat_scp = scp.evaluate_conformal_prediction(
            scores_dict, ALPHA_LIST, save_dir=save_dir
        )
        for alpha in ALPHA_LIST:
            evaluation_scp[alpha].evaluate_and_add_to_list(
                test_acc, train_acc, val_acc, runtime_scp,
                prediction_sets_scp[alpha], qhat_scp[alpha], data, split,
            )
            metrics_df_scp.append(evaluation_scp[alpha].create_df())

        print("################################### Full Conformal Prediction")
        fcp = FullConformalPrediction(data, model, split, device)
        _, test_accuracy, train_accuracy, val_accuracy, runtime_fcp = fcp.train_models(
            EPOCHS, torch.nn.CrossEntropyLoss(), torch.optim.Adam,
            dict(lr=0.01, weight_decay=5e-4), save_dir=save_dir,
        )
        prediction_sets_fcp, qhat_fcp = fcp.evaluate_conformal_prediction(
            scores_dict, ALPHA_LIST, save_dir=save_dir
        )
        for alpha in ALPHA_LIST:
            evaluation_fcp[alpha].evaluate_and_add_to_list(
                test_accuracy, train_accuracy, val_accuracy, runtime_fcp,
                prediction_sets_fcp[alpha], qhat_fcp[alpha], data, split,
            )
            metrics_df_fcp.append(evaluation_fcp[alpha].create_df())

    csv_dir = os.path.join(results_dir, "csv")
    os.makedirs(csv_dir, exist_ok=True)
    filename_prefix = (
        f"{DATASET_NAME}_{model_name}_train{int(TRAIN_RATIO * 100)}pct_"
        f"features{feature_dim}_calib{calibration_label}pct_runs{N_RUNS}"
    )
    pd.DataFrame(data_split_dict).to_csv(
        os.path.join(csv_dir, f"{filename_prefix}_data_splits.csv"), index=True
    )
    metrics_df = pd.concat([frame for pair in zip(metrics_df_scp, metrics_df_fcp) for frame in pair])
    metrics_df.to_csv(os.path.join(csv_dir, f"{filename_prefix}_metrics_df.csv"))
    get_aggregated_metrics_df(metrics_df, data).to_csv(
        os.path.join(csv_dir, f"{filename_prefix}_metrics_df_aggregated.csv")
    )


for requested_feature_dim in FEATURE_DIMS:
    load_feature_dimension(requested_feature_dim)
    print(f"================================ Feature dimension: {feature_dim} =================================")
    feature_dimension_records = []
    cumulative_variance = 0.0
    for component, variance_ratio in enumerate(pca_explained_variance_ratio, start=1):
        cumulative_variance += float(variance_ratio)
        feature_dimension_records.append({
            "Dataset": DATASET_NAME,
            "Requested Feature Dimension": requested_feature_dim,
            "Feature Dimension": feature_dim,
            "Component": component,
            "Explained Variance Ratio": float(variance_ratio),
            "Cumulative Explained Variance Ratio": cumulative_variance,
        })
        print(f"Component {component}: Explained Variance Ratio = {variance_ratio:.4f}, Cumulative Explained Variance Ratio = {cumulative_variance:.4f}")
    save_explained_variance(feature_dimension_records, feature_dim)
    for calibration_ratio in CALIBRATION_RATIOS:
        print(f"================================ Calibration ratio: {calibration_ratio} =================================")
        run_sweep_value(calibration_ratio)
