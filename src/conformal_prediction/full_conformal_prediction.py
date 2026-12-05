""" Full Conformal Prediction """

import copy
import time
import os
import torch
import numpy as np

from models.model_helpers import train, load_model

class FullConformalPrediction():

  def __init__(self, data, model, split, device):
    self.device = device
    self.data = data.to(self.device)
    self.model = model
    self.split = split

    self.model_dict = {}

    self.test_accuracy_dict = {}
    self.test_accuracy_dict["true"] = []
    self.test_accuracy_dict["false"] = []
    self.test_accuracy_dict["all"] = []

    self.train_accuracy_dict = {}
    self.train_accuracy_dict["true"] = []
    self.train_accuracy_dict["false"] = []
    self.train_accuracy_dict["all"] = []

    self.val_accuracy_dict = {}
    self.val_accuracy_dict["true"] = []
    self.val_accuracy_dict["false"] = []
    self.val_accuracy_dict["all"] = []

  def train_models(self, epochs, criterion, optimizer_class, optimizer_kwargs, save_dir=None):
    if save_dir:
      os.makedirs(save_dir, exist_ok=True)

    possible_y_values = torch.unique(self.data.y).cpu().numpy()

    new_split = dict(self.split)
    new_split['train_idx'] = self.split['train_idx'] + self.split['calib_idx']

    len_train = len(new_split['train_idx'])
    len_test = len(new_split['test_idx'])
    len_y = len(possible_y_values)

    start = time.time()
    for i in range(len_test):
      TEST_IDX = new_split['test_idx'][i]

      # Add the test point to training data
      new_split['train_idx'] = new_split['train_idx'] + [TEST_IDX]
      true_y = int(self.data.y[TEST_IDX].item())

      for y in possible_y_values:
          # Set new y label
          self.data.y[TEST_IDX] = y

          # Define new model
          model_copy = copy.deepcopy(self.model).to(self.device)
          optimizer = optimizer_class(model_copy.parameters(), **optimizer_kwargs)
          optimizer.state.clear()

          # Train the model with the additional new test point
          output, loss = train(model_copy, self.data, new_split, optimizer, epochs, criterion, verbose=False)
          pred = output.argmax(dim=1)

          # Save the trained model state dict
          model_copy.eval()
          model_name = f'modelDict_testidx_{i}_y_{y}.pt'
          self.model_dict[model_name] = copy.deepcopy(model_copy.state_dict())

          train_acc = (pred[self.split['train_idx']] == self.data.y[self.split['train_idx']]).float().mean().item()
          val_acc = (pred[self.split['val_idx']] == self.data.y[self.split['val_idx']]).float().mean().item()
          test_acc  = (pred[self.split['test_idx']] == self.data.y[self.split['test_idx']]).float().mean().item()
          self.train_accuracy_dict["all"].append(train_acc)
          self.val_accuracy_dict["all"].append(val_acc)
          self.test_accuracy_dict["all"].append(test_acc)

          if (y == true_y):
            self.test_accuracy_dict["true"].append(test_acc)
            self.train_accuracy_dict["true"].append(train_acc)
            self.val_accuracy_dict["true"].append(val_acc)
          else:
            self.test_accuracy_dict["false"].append(test_acc)
            self.train_accuracy_dict["false"].append(train_acc)
            self.val_accuracy_dict["false"].append(val_acc)

          if save_dir:
            trained_state = copy.deepcopy(model_copy.state_dict())
            path = os.path.join(save_dir, model_name)
            torch.save(trained_state, path)
            #print(f"Saved model weights to: {path}")

          self.data.y[TEST_IDX] = true_y

      # Remove last test index from train index
      new_split['train_idx'].remove(TEST_IDX)

    end = time.time()
    runtime = end - start
    print('============================================')
    print(f'TRAINING TIME: {runtime}')
    print('============================================')
    return self.model_dict, self.test_accuracy_dict, self.train_accuracy_dict, self.val_accuracy_dict, runtime


  def evaluate_conformal_prediction(self, scores_dict, alpha_list, save_dir=None):
    print("Start evaluating Full Conformal Prediction...")

    new_split = dict(self.split)
    new_split['train_idx'] = self.split['train_idx'] + self.split['calib_idx']

    possible_y_values = torch.unique(self.data.y).cpu().numpy()

    len_train = len(new_split['train_idx'])
    len_test = len(new_split['test_idx'])
    len_y = len(possible_y_values)

    prediction_sets_allAlpha = {}

    # Dictionaries to store results for each conformal score
    qhat_list_allAlpha = {alpha: {score_name: [] for score_name in scores_dict.keys()} for alpha in alpha_list}
    prediction_sets_allAlpha = {alpha: {score_name: [] for score_name in scores_dict.keys()} for alpha in alpha_list}

    for i in range(len_test):
      TEST_IDX = self.split['test_idx'][i]

      for alpha in alpha_list:
        for score_name, score in scores_dict.items():
          qhat_list_allAlpha[alpha][score_name].append([])
          prediction_sets_allAlpha[alpha][score_name].append([None] * len_y)

      for y in possible_y_values:
        # Load the current model
        if save_dir:
          current_model = load_model(self.device, self.model, i, y, save_dir)
        else:
          current_model = load_model(self.device, self.model, i, y, self.model_dict)
        current_model.eval()
        output = current_model(self.data.x, self.data.edge_index).detach().cpu()

        # Conformal Prediction
        for score_name, score in scores_dict.items():

            # CP: Calculate score on training points
            train_labels = self.data.y[new_split['train_idx']].cpu()
            train_scores_allLabels = score.calculate_score(output)[new_split['train_idx']]
            train_scores = train_scores_allLabels[np.arange(len_train), train_labels]

            # CP: Calculate score on test point
            test_scores = score.calculate_score(output)[[TEST_IDX]]

            # CP: Get adjusted quantile
            for alpha in alpha_list:
                q_level = np.ceil((len_train+1)*(1-alpha))/len_train
                qhat=torch.quantile(train_scores, q_level, interpolation='higher')
                qhat_list_allAlpha[alpha][score_name][-1].append(float(qhat.detach()))

                # CP: Form prediction sets and check if y satisfies condition (i.e. is in prediction set)
                prediction_sets_y = (test_scores <= qhat)

                prediction_sets_allAlpha[alpha][score_name][-1][y] = bool(prediction_sets_y[0, y])

    for alpha, values in prediction_sets_allAlpha.items():
        prediction_sets_allAlpha[alpha] = {score: torch.tensor(sets, dtype=torch.bool) for score, sets in values.items()}

    return prediction_sets_allAlpha, qhat_list_allAlpha
