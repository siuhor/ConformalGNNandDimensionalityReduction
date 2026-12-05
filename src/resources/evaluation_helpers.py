import numpy as np
import pandas as pd
import torch

from conformal_prediction.metrics import get_idx_big, get_idx_small, get_prediction_set_sizes, get_correct_prediction_sets, get_empirical_coverage_per_label, visualize_tsne_set_sizes, get_prediction_set_sizes_per_label, metric_singleton_hit_ratio, metric_empty_set_ratio
from models.model_helpers import get_embeddings, load_model
from resources.dataset_helpers import get_ratio_node_adjacent_to


class evaluation():

    def __init__(self, model_class_name, dataset_name, scores_dict, alpha, cp_type, iter):
        self.iter = iter

        self.model_class_name = model_class_name
        self.dataset_name = dataset_name

        self.scores_dict = scores_dict
        self.alpha = alpha
        self.cp_type = cp_type

        self.len_train = 0
        self.len_calib = 0
        self.len_test = 0

        # Empty dict for the metrics
        self.iter_dict = {score_name: self.iter for score_name in self.scores_dict.keys()}
        self.model_class_name_dict = {score_name: self.model_class_name for score_name in self.scores_dict.keys()}
        self.dataset_name_dict = {score_name: self.dataset_name for score_name in self.scores_dict.keys()}
        self.alpha_dict = {score_name: self.alpha for score_name in self.scores_dict.keys()}
        self.cp_dict = {score_name: self.cp_type for score_name in self.scores_dict.keys()}

        self.runtime_dict = {score_name: [] for score_name in self.scores_dict.keys()}

        self.len_train_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.len_calib_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.len_test_dict = {score_name: [] for score_name in self.scores_dict.keys()}

        self.sample_per_label_train_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.sample_per_label_test_dict = {score_name: [] for score_name in self.scores_dict.keys()}

        self.train_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.train_average_true_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.train_variance_true_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.train_average_false_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.train_variance_false_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}

        self.val_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.val_average_true_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.val_variance_true_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.val_average_false_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.val_variance_false_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        
        self.test_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.test_average_true_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.test_variance_true_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.test_average_false_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.test_variance_false_accuracy_dict = {score_name: [] for score_name in self.scores_dict.keys()}

        self.qhat_average_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.qhat_variance_dict = {score_name: [] for score_name in self.scores_dict.keys()}

        self.set_size_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.set_size_per_label_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.min_set_size_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.max_set_size_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.small_sets_trainAdj_ratio_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.big_sets_trainAdj_ratio_dict = {score_name: [] for score_name in self.scores_dict.keys()}

        self.empirical_coverage_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.empirical_coverage_per_label_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.singleton_hit_ratio_dict = {score_name: [] for score_name in self.scores_dict.keys()}
        self.empty_set_ratio_dict = {score_name: [] for score_name in self.scores_dict.keys()}


    def evaluate_and_add_to_list(self, test_accuracy_dict, train_accuracy_dict, val_accuracy_dict, runtime, prediction_sets, qhat_dict, data, split):
        split = split.copy()
        if (self.cp_type == 'FCP'):
            split['train_idx'] = split['train_idx'] + split['calib_idx']
            split['calib_idx'] = []
        self.len_train = len(split['train_idx'])
        self.len_calib = len(split['calib_idx'])
        self.len_test = len(split['test_idx'])

        self.len_train_dict = {score_name: self.len_train for score_name in self.scores_dict.keys()}
        self.len_calib_dict = {score_name: self.len_calib for score_name in self.scores_dict.keys()}
        self.len_test_dict = {score_name: self.len_test for score_name in self.scores_dict.keys()}

        possible_y_values = torch.unique(data.y).cpu().numpy()
        label_train_idx = [np.where(data.y[split['train_idx']].cpu().numpy() == y)[0] for y in possible_y_values]
        samples_per_label_train = [len(idx) for idx in label_train_idx]
        label_test_idx = [np.where(data.y[split['test_idx']].cpu().numpy() == y)[0] for y in possible_y_values]
        samples_per_label_test = [len(idx) for idx in label_test_idx]

        self.sample_per_label_train_dict = {score_name: samples_per_label_train for score_name in self.scores_dict.keys()}
        self.sample_per_label_test_dict = {score_name: samples_per_label_test for score_name in self.scores_dict.keys()}

        if isinstance(test_accuracy_dict, dict):
          test_accuracy_list = test_accuracy_dict["all"]
          test_true_accuracy_list = test_accuracy_dict["true"]
          test_false_accuracy_list = test_accuracy_dict["false"]

          train_accuracy_list = train_accuracy_dict["all"]
          train_true_accuracy_list = train_accuracy_dict["true"]
          train_false_accuracy_list = train_accuracy_dict["false"]

          val_accuracy_list = val_accuracy_dict["all"]
          val_true_accuracy_list = val_accuracy_dict["true"]
          val_false_accuracy_list = val_accuracy_dict["false"]

        else:
          test_accuracy_list = test_accuracy_dict
          train_accuracy_list = train_accuracy_dict
          val_accuracy_list = val_accuracy_dict

          test_true_accuracy_list = 0
          test_false_accuracy_list = 0
          train_true_accuracy_list = 0
          train_false_accuracy_list = 0
          val_true_accuracy_list = 0
          val_false_accuracy_list = 0

        for score_name, score in self.scores_dict.items():
            self.runtime_dict[score_name] = runtime
            self.test_accuracy_dict[score_name] = np.mean(test_accuracy_list)
            self.test_average_true_accuracy_dict[score_name] = np.mean(test_true_accuracy_list)
            self.test_variance_true_accuracy_dict[score_name] = np.var(test_true_accuracy_list)
            self.test_average_false_accuracy_dict[score_name] = np.mean(test_false_accuracy_list)
            self.test_variance_false_accuracy_dict[score_name] = np.var(test_false_accuracy_list)

            self.train_accuracy_dict[score_name] = np.mean(train_accuracy_list)
            self.train_average_true_accuracy_dict[score_name] = np.mean(train_true_accuracy_list)
            self.train_variance_true_accuracy_dict[score_name] = np.var(train_true_accuracy_list)
            self.train_average_false_accuracy_dict[score_name] = np.mean(train_false_accuracy_list)
            self.train_variance_false_accuracy_dict[score_name] = np.var(train_false_accuracy_list)

            self.val_accuracy_dict[score_name] = np.mean(val_accuracy_list)
            self.val_average_true_accuracy_dict[score_name] = np.mean(val_true_accuracy_list)
            self.val_variance_true_accuracy_dict[score_name] = np.var(val_true_accuracy_list)
            self.val_average_false_accuracy_dict[score_name] = np.mean(val_false_accuracy_list)
            self.val_variance_false_accuracy_dict[score_name] = np.var(val_false_accuracy_list)

            self.qhat_average_dict[score_name] = np.mean(qhat_dict[score_name])
            self.qhat_variance_dict[score_name] = np.var(qhat_dict[score_name])

            prediction_set_sizes, average_set_size, max_size, min_size = get_prediction_set_sizes(prediction_sets[score_name])
            _, average_set_size_per_label=get_prediction_set_sizes_per_label(prediction_sets[score_name], data, split, split_idx='test_idx', verbose=False)
            correct_predictions, empirical_coverage = get_correct_prediction_sets(prediction_sets[score_name], data, split, verbose=False)
            empirical_coverage_per_label=get_empirical_coverage_per_label(prediction_sets[score_name], data, split, split_idx='test_idx', verbose=False)
            singleton_hit_ratio = metric_singleton_hit_ratio(prediction_sets[score_name], data, split)
            empty_set_ratio = metric_empty_set_ratio(prediction_sets[score_name])

            small_sets_trainAdj_ratio = get_ratio_node_adjacent_to(data.cpu(), get_idx_small(prediction_sets[score_name]), split['train_idx'])
            big_sets_trainAdj_ratio = get_ratio_node_adjacent_to(data.cpu(), get_idx_big(prediction_sets[score_name]), split['train_idx'])

            self.set_size_dict[score_name] = float(average_set_size)
            self.set_size_per_label_dict[score_name] = average_set_size_per_label
            self.min_set_size_dict[score_name] = float(min_size)
            self.max_set_size_dict[score_name] = float(max_size)
            self.small_sets_trainAdj_ratio_dict[score_name] = torch.mean(small_sets_trainAdj_ratio)
            self.big_sets_trainAdj_ratio_dict[score_name] = torch.mean(big_sets_trainAdj_ratio)
            self.empirical_coverage_dict[score_name] = float(empirical_coverage)
            self.empirical_coverage_per_label_dict[score_name] = empirical_coverage_per_label
            self.singleton_hit_ratio_dict[score_name] = float(singleton_hit_ratio)
            self.empty_set_ratio_dict[score_name] = float(empty_set_ratio)

    def create_df(self):
        metrics_df = {'Iteration': self.iter_dict,
                   'Model Class': self.model_class_name_dict,
                   'Dataset': self.dataset_name_dict,
                   'Alpha': self.alpha_dict,
                   'CP Type': self.cp_dict,
                   'Train Set Size': self.len_train_dict,
                   'Calib Set Size': self.len_calib_dict,
                   'Test Set Size': self.len_test_dict,

                   'Runtime': self.runtime_dict,

                   'Train Accuracy': self.train_accuracy_dict,
                   'Train Accuracy TRUE (Average)': self.train_average_true_accuracy_dict,
                   'Train Accuracy TRUE (Variance)': self.train_variance_true_accuracy_dict,
                   'Train Accuracy FALSE (Average)': self.train_average_false_accuracy_dict,
                    'Train Accuracy FALSE (Variance)': self.train_variance_false_accuracy_dict,

                   'Test Accuracy': self.test_accuracy_dict,
                   'Test Accuracy TRUE (Average)': self.test_average_true_accuracy_dict,
                   'Test Accuracy TRUE (Variance)': self.test_variance_true_accuracy_dict,
                   'Test Accuracy FALSE (Average)': self.test_average_false_accuracy_dict,
                   'Test Accuracy FALSE (Variance)': self.test_variance_false_accuracy_dict,

                   'Validation Accuracy': self.val_accuracy_dict,
                   'Validation Accuracy TRUE (Average)': self.val_average_true_accuracy_dict,
                   'Validation Accuracy TRUE (Variance)': self.val_variance_true_accuracy_dict,
                   'Validation Accuracy FALSE (Average)': self.val_average_false_accuracy_dict,
                   'Validation Accuracy FALSE (Variance)': self.val_variance_false_accuracy_dict,

                   'Qhat (Average)': self.qhat_average_dict,
                   'Qhat (Variance)': self.qhat_variance_dict,

                   'Efficiency': self.set_size_dict,
                   'Min Set Size': self.min_set_size_dict,
                   'Max Set Size': self.max_set_size_dict,

                   'Train Adj Ratio for Small Sets': self.small_sets_trainAdj_ratio_dict,
                   'Train Adj Ratio for Big Sets': self.big_sets_trainAdj_ratio_dict,

                   'Empirical Coverage': self.empirical_coverage_dict,
                   'Singleton Hit Ratio': self.singleton_hit_ratio_dict,
                   'Empty Set Ratio': self.empty_set_ratio_dict
        }

        samples_per_label_train_df = pd.DataFrame(self.sample_per_label_train_dict).T
        samples_per_label_train_df.columns = [f"Train Samples per label ({i})" for i in range(samples_per_label_train_df.shape[1])]
        metrics_df = pd.concat([pd.DataFrame(metrics_df), samples_per_label_train_df], axis=1)

        samples_per_label_test_df = pd.DataFrame(self.sample_per_label_test_dict).T
        samples_per_label_test_df.columns = [f"Test Samples per label ({i})" for i in range(samples_per_label_test_df.shape[1])]
        metrics_df = pd.concat([pd.DataFrame(metrics_df), samples_per_label_test_df], axis=1)

        efficiency_per_label_df = pd.DataFrame(self.set_size_per_label_dict).T
        efficiency_per_label_df.columns = [f"Efficiency per label ({i})" for i in range(efficiency_per_label_df.shape[1])]
        metrics_df = pd.concat([pd.DataFrame(metrics_df), efficiency_per_label_df], axis=1)

        empirical_coverage_per_label_df = pd.DataFrame(self.empirical_coverage_per_label_dict).T
        empirical_coverage_per_label_df.columns = [f"Empirical Coverage per label ({i})" for i in range(empirical_coverage_per_label_df.shape[1])]
        metrics_df = pd.concat([pd.DataFrame(metrics_df), empirical_coverage_per_label_df], axis=1)

        metrics_df = metrics_df.map(clean_value)

        return metrics_df


def clean_value(x):
    if isinstance(x, (list, tuple)):
        return [clean_value(v) for v in x]
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x

def get_aggregated_metrics_df(metrics_df, data):
  groupBy_columns = [metrics_df.index, 'Model Class', 'Dataset', 'Alpha', 'CP Type', 'Train Set Size', 'Calib Set Size', 'Test Set Size']
  #emp_cov_col = [item for x in torch.unique(data.y) for item in (f"Empirical Coverage per label ({x}) (overall average)", f"Empirical Coverage per label ({x}) (overall variance)")]
  train_sample_col = [f"Train Samples per label ({x})" for x in torch.unique(data.y)]
  test_sample_col = [f"Test Samples per label ({x})" for x in torch.unique(data.y)]
  eff_col = [f"Efficiency per label ({x})" for x in torch.unique(data.y)]
  emp_cov_col = [f"Empirical Coverage per label ({x})" for x in torch.unique(data.y)]

  metrics_df_aggregated = metrics_df[['Model Class', 'Dataset', 'Alpha', 'CP Type', 'Train Set Size', 'Calib Set Size', 'Test Set Size',
              'Runtime',

              'Train Accuracy',
              'Train Accuracy TRUE (Average)',
              'Train Accuracy TRUE (Variance)',
              'Train Accuracy FALSE (Average)',
              'Train Accuracy FALSE (Variance)',

              'Test Accuracy',
              'Test Accuracy TRUE (Average)',
              'Test Accuracy TRUE (Variance)',
              'Test Accuracy FALSE (Average)',
              'Test Accuracy FALSE (Variance)',

              'Validation Accuracy',
              'Validation Accuracy TRUE (Average)',
              'Validation Accuracy TRUE (Variance)',
              'Validation Accuracy FALSE (Average)',
              'Validation Accuracy FALSE (Variance)',

              'Qhat (Average)',
              'Qhat (Variance)',

              'Efficiency',

              'Train Adj Ratio for Small Sets',
              'Train Adj Ratio for Big Sets',

              'Empirical Coverage',
              'Singleton Hit Ratio',
              'Empty Set Ratio',
              ] + train_sample_col + test_sample_col + eff_col + emp_cov_col].groupby(groupBy_columns).agg(['mean', 'var'])
  return metrics_df_aggregated



def get_idx_fcp_big_scp_small(prediction_sets_allAlpha_fcp, prediction_sets_allAlpha_scp, scores_dict, alpha_list):
  idx_fcp_big_scp_small = {alpha: {} for alpha in alpha_list}
  for alpha in alpha_list:
      idx_fcp_big_scp_small[alpha] = {}
      for score_name, score in scores_dict.items():
          set_sizes_fcp = torch.sum(prediction_sets_allAlpha_fcp[alpha][score_name], axis=1)
          set_sizes_scp = torch.sum(prediction_sets_allAlpha_scp[alpha][score_name], axis=1)
          fcp_big = set_sizes_fcp > 5
          idx_fcp_big = fcp_big.nonzero().squeeze(1)
          idx_fcp_big_scp_small[alpha][score_name] = idx_fcp_big[set_sizes_scp[idx_fcp_big] < 4]
          #print(f'Index in test split where FCP sets are higher than SCP ({alpha}, {score_name}): {idx_fcp_big_scp_small[alpha][score_name]}')
          #print(f'Their true class label: {[data.y[split['test_idx'][x]].cpu() for x in idx_fcp_big_scp_small[alpha][score_name]]}')
  return idx_fcp_big_scp_small

def get_idx_fcp_small_scp_small(prediction_sets_allAlpha_fcp, prediction_sets_allAlpha_scp, scores_dict, alpha_list):
  idx_fcp_small_scp_small = {alpha: {} for alpha in alpha_list}
  for alpha in alpha_list:
      idx_fcp_small_scp_small[alpha] = {}
      for score_name, score in scores_dict.items():
          set_sizes_fcp = torch.sum(prediction_sets_allAlpha_fcp[alpha][score_name], axis=1)
          set_sizes_scp = torch.sum(prediction_sets_allAlpha_scp[alpha][score_name], axis=1)
          fcp_small = set_sizes_fcp == 1
          idx_fcp_small = fcp_small.nonzero().squeeze(1)
          idx_fcp_small_scp_small[alpha][score_name] = idx_fcp_small[set_sizes_scp[idx_fcp_small] == 1]
          #print(f'Index in test split where FCP and SCP sets are low ({alpha}, {score_name}): {idx_fcp_small_scp_small[alpha][score_name]}')
          #print(f'Their true class label: {[data.y[split['test_idx'][x]].cpu() for x in idx_fcp_small_scp_small[alpha][score_name]]}')
  return idx_fcp_small_scp_small


def get_idx_fcp_wrong_scp_correct(data, prediction_sets_allAlpha_fcp, prediction_sets_allAlpha_scp, scores_dict, alpha_list, split):
    idx_fcp_wrong_scp_correct = {alpha: {} for alpha in alpha_list}
    true_y_test_label = data.y[split['test_idx']]
    for alpha in alpha_list:
        idx_fcp_wrong_scp_correct[alpha] = {}
        for score_name, score in scores_dict.items():
            fcp_wrong = [x if prediction_sets_allAlpha_fcp[alpha][score_name][x][true_y_test_label[x]] == False else 0 for x in range(len(split['test_idx']))]
            scp_correct = [x if prediction_sets_allAlpha_scp[alpha][score_name][x][true_y_test_label[x]] == True else 0 for x in range(len(split['test_idx']))]
            idx_fcp_wrong = [x for x in fcp_wrong if x != 0]
            idx_scp_correct = [x for x in scp_correct if x != 0]
            idx_fcp_wrong_scp_correct[alpha][score_name] = list(set(idx_fcp_wrong).intersection(idx_scp_correct))
            #print(f'Index in test split where FCP sets are wrong but SCP correct ({alpha}, {score_name}): {idx_fcp_wrong_scp_correct[alpha][score_name]}')
            #print(f'Their true class label: {[data.y[split['test_idx'][x]].cpu() for x in idx_fcp_wrong_scp_correct[alpha][score_name]]}')
    return idx_fcp_wrong_scp_correct

def get_idx_fcp_correct_scp_wrong(data, prediction_sets_allAlpha_fcp, prediction_sets_allAlpha_scp, scores_dict, alpha_list, split):
    idx_fcp_correct_scp_wrong = {alpha: {} for alpha in alpha_list}
    true_y_test_label = data.y[split['test_idx']]
    for alpha in alpha_list:
        idx_fcp_correct_scp_wrong[alpha] = {}
        for score_name, score in scores_dict.items():
            fcp_correct = [x if prediction_sets_allAlpha_fcp[alpha][score_name][x][true_y_test_label[x]] == True else 0 for x in range(len(split['test_idx']))]
            scp_wrong = [x if prediction_sets_allAlpha_scp[alpha][score_name][x][true_y_test_label[x]] == False else 0 for x in range(len(split['test_idx']))]
            idx_fcp_correct = [x for x in fcp_correct if x != 0]
            idx_scp_wrong = [x for x in scp_wrong if x != 0]
            idx_fcp_correct_scp_wrong[alpha][score_name] = list(set(idx_fcp_correct).intersection(idx_scp_wrong))
            #print(f'Index in test split where FCP sets are correct but SCP wrong ({alpha}, {score_name}): {idx_fcp_correct_scp_wrong[alpha][score_name]}')
            #print(f'Their true class label: {[data.y[split['test_idx'][x]].cpu() for x in idx_fcp_correct_scp_wrong[alpha][score_name]]}')
    return idx_fcp_correct_scp_wrong



def compare_fcp_scp_idx(data, model, split, score_name, alpha, prediction_sets_allAlpha_fcp, qhat_dict_allAlpha_fcp, model_dict_fcp, prediction_sets_allAlpha_scp, qhat_dict_allAlpha_scp, model_output_scp, idx, tsne_plot=False):
    possible_y_values = torch.unique(data.y)
    print('\n############## Index:', idx)
    print('True y: ', data.y[split['test_idx'][idx]].cpu())
    print('### SCP ######')
    print(prediction_sets_allAlpha_scp[alpha][score_name][idx])
    print(torch.softmax(model_output_scp[split['test_idx'][idx]], dim=0))
    print(f'qhat: {qhat_dict_allAlpha_scp[alpha][score_name]}')

    if (tsne_plot):
        second_split = dict(split)
        second_split['test_idx'] = second_split['test_idx'][idx]
        prediction_sets_scp_idx = {k: torch.stack([v[idx]]) for k, v in prediction_sets_allAlpha_scp[alpha].items()}
        visualize_tsne_set_sizes(h, data, prediction_sets_scp_idx[score_name], second_split, f'SCP {score_name} (true label: {data.y[split["test_idx"][idx]]})')

    print('\n### FCP ######')
    print(prediction_sets_allAlpha_fcp[alpha][score_name][idx])
    for y in possible_y_values:
            # Load the current model
            current_model, = load_model(model, idx, y, model_dict_fcp)
            print(f'qhat: {qhat_dict_allAlpha_fcp[alpha][score_name][idx][y]}')

            if (tsne_plot):
                h = get_embeddings(current_model, data)
                second_split = dict(split)
                second_split['test_idx'] = second_split['test_idx'][idx]
                prediction_sets_fcp_idx = {k: torch.stack([v[idx]]) for k, v in prediction_sets_allAlpha_fcp[alpha].items()}
                visualize_tsne_set_sizes(h, data, prediction_sets_fcp_idx[score_name], second_split, f'FCP {score_name} (trained label: {y}, true label: {data.y[split["test_idx"][idx]]})')