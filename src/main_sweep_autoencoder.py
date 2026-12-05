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
from resources.autoencoder_helpers import train_feature_autoencoder
from resources.dataset_helpers import load_dataset, split_calib_data_random, split_data
from resources.evaluation_helpers import evaluation, get_aggregated_metrics_df

load_dotenv()


def _read_float_list(name, default):
    value = os.environ.get(name)
    return tuple(float(item) for item in value.split(',')) if value else default


def _read_int_list(name, default):
    value = os.environ.get(name)
    return tuple(int(item) for item in value.split(',')) if value else default


def _read_bool(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    if value.upper() not in {'TRUE', 'FALSE'}:
        raise ValueError(f'{name} must be TRUE or FALSE, got {value}')
    return value.upper() == 'TRUE'


CALIBRATION_RATIOS = _read_float_list('CALIBRATION_RATIOS', (0.05, 0.1, 0.3, 0.5))
LATENT_DIMS = _read_int_list('LATENT_DIMS', (100,))
ALPHA_LIST = [0.05, 0.1, 0.15, 0.2]
EPOCHS = 200
AE_EPOCHS = int(os.environ.get('AE_EPOCHS', 2500))
AE_HIDDEN_DIM = int(os.environ.get('AE_HIDDEN_DIM', 1024))
AE_DROPOUT = float(os.environ.get('AE_DROPOUT', 0.0))
AE_SEED = int(os.environ.get('AE_SEED', 0))
N_RUNS = int(os.environ['N_RUNS'])
DATASET_NAME = os.environ['DATASET_NAME']
TRAIN_RATIO = float(os.environ['TRAIN_RATIO'])
VALIDATION_RATIO = float(os.environ.get('VALIDATION_RATIO', 0.1))
TEST_RATIO = float(os.environ['TEST_RATIO'])
SAVE_MODELS = _read_bool('SAVE_MODELS')
NORMALIZE_FEATURES = _read_bool('NORMALIZE_FEATURES', False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dataset = None
data = None
latent_dim = None
model_name = GCN.__name__
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..'))
RESULTS_FOLDERNAME = os.environ.get('RESULTS_FOLDERNAME', 'resultsAutoencoder')
results_dir = os.path.join(project_root, RESULTS_FOLDERNAME)


def create_scores_dict():
    return {
        'TPS': ThresholdPredictionSets(),
        'APS': AdaptivePredictionSets(),
        'RAPS': RegularizedAdaptivePredictionSets(lam_reg=0.05, k_reg=2),
        'DAPS': DiffusedAdaptivePredictionSets(
            neigh_coef=0.6,
            edge_index=data.edge_index,
            n_vertices=data.x.shape[0],
            NonconformalScore=AdaptivePredictionSets(),
        ),
    }


def load_autoencoded_data(requested_latent_dim):
    global dataset, data, latent_dim
    dataset, data = load_dataset(
        dataset_name=DATASET_NAME,
        normalize_features=NORMALIZE_FEATURES,
    )
    data.to(device)
    _, encoded_features, reconstruction_loss = train_feature_autoencoder(
        data.x,
        latent_dim=requested_latent_dim,
        hidden_dim=AE_HIDDEN_DIM,
        dropout=AE_DROPOUT,
        epochs=AE_EPOCHS,
        device=device,
        seed=AE_SEED,
    )
    data.x = encoded_features
    data.num_features = encoded_features.shape[1]
    latent_dim = data.num_features
    return reconstruction_loss


def run_sweep_value(calibration_ratio):
    metrics_df_scp = []
    metrics_df_fcp = []
    data_split_dict = []
    scores_dict = create_scores_dict()
    calibration_label = int(calibration_ratio * 100)

    for iteration in range(N_RUNS):
        print(f'################################### Iteration {iteration} ###################################')
        n_train = int(TRAIN_RATIO * data.num_nodes)
        n_test = round(TEST_RATIO * data.num_nodes)
        n_calib = round(calibration_ratio * data.num_nodes)
        data_split = split_data(
            data, train_ratio=TRAIN_RATIO, val_ratio=VALIDATION_RATIO
        )
        split = split_calib_data_random(
            data_split,
            calib_ratio=calibration_ratio,
            idx_name='test_idx',
            calib_size=n_calib,
            test_size=n_test,
        )
        data_split_dict.append({key: ', '.join(map(str, values)) for key, values in split.items()})

        evaluation_scp = {
            alpha: evaluation(model_name, DATASET_NAME, scores_dict, alpha, 'SCP', iteration)
            for alpha in ALPHA_LIST
        }
        evaluation_fcp = {
            alpha: evaluation(model_name, DATASET_NAME, scores_dict, alpha, 'FCP', iteration)
            for alpha in ALPHA_LIST
        }
        model = GCN(
            in_channels=data.num_features,
            hidden_channels=16,
            out_channels=dataset.num_classes,
        )
        save_dir = None
        if SAVE_MODELS:
            trained_models_dir = os.path.join(results_dir, 'trained_models')
            os.makedirs(trained_models_dir, exist_ok=True)
            save_dir = os.path.join(
                trained_models_dir,
                f'{DATASET_NAME}_{model_name}_train{int(TRAIN_RATIO * 100)}pct_'
                f'features{latent_dim}_calib{calibration_label}pct_run{iteration}',
            )

        print('################################### Split Conformal Prediction')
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

        print('################################### Full Conformal Prediction')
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

    csv_dir = os.path.join(results_dir, 'csv')
    os.makedirs(csv_dir, exist_ok=True)
    filename_prefix = (
        f'{DATASET_NAME}_{model_name}_train{int(TRAIN_RATIO * 100)}pct_'
        f'latentDim{latent_dim}_calib{calibration_label}pct_runs{N_RUNS}'
    )
    pd.DataFrame(data_split_dict).to_csv(
        os.path.join(csv_dir, f'{filename_prefix}_data_splits.csv'), index=True
    )
    metrics_df = pd.concat([frame for pair in zip(metrics_df_scp, metrics_df_fcp) for frame in pair])
    metrics_df.to_csv(os.path.join(csv_dir, f'{filename_prefix}_metrics_df.csv'))
    get_aggregated_metrics_df(metrics_df, data).to_csv(
        os.path.join(csv_dir, f'{filename_prefix}_metrics_df_aggregated.csv')
    )
    print('Saved metrics to CSV files in', csv_dir)


for requested_latent_dim in LATENT_DIMS:
    reconstruction_loss = load_autoencoded_data(requested_latent_dim)
    print(
        f'================================ Latent dimension: {latent_dim}; '
        f'reconstruction loss: {reconstruction_loss:.6g} ================================='
    )
    for calibration_ratio in CALIBRATION_RATIOS:
        print(f'================================ Calibration ratio: {calibration_ratio} =================================')
        run_sweep_value(calibration_ratio)
