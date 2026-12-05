""" Split Conformal Prediction """

import copy
import time
import os
import torch
import numpy as np

from models.model_helpers import train

class SplitConformalPrediction():

  def __init__(self, data, model, split, device):
    self.device = device
    self.data = data.to(self.device)
    self.model = model
    self.split = split

    self.model_output = None


  # Train a copy of the given model
  def train_model(self, epochs, criterion, optimizer_class, optimizer_kwargs, save_dir=None):

    if save_dir:
      os.makedirs(save_dir, exist_ok=True)

    start = time.time()

    # Define new model
    model_copy = copy.deepcopy(self.model).to(self.device)
    optimizer = optimizer_class(model_copy.parameters(), **optimizer_kwargs)
    optimizer.state.clear()

    # Train the model
    t = time.time()
    output, loss = train(model_copy, self.data, self.split, optimizer, epochs, criterion, verbose=False)
    print("training:", time.time() - t)

    pred = output.argmax(dim=1)
    train_acc = (pred[self.split['train_idx']] == self.data.y[self.split['train_idx']]).float().mean().item()
    val_acc = (pred[self.split['val_idx']] == self.data.y[self.split['val_idx']]).float().mean().item()
    test_acc  = (pred[self.split['test_idx']] == self.data.y[self.split['test_idx']]).float().mean().item()
    self.model= model_copy
    self.model_output = output.detach().cpu()

    if save_dir:
        model_name = f"modelDict_SCP.pt"
        trained_state = copy.deepcopy(model_copy.state_dict())
        path = os.path.join(save_dir, model_name)
        torch.save(trained_state, path)
        #print(f"Saved model weights to: {path}")

    end = time.time()
    runtime = end - start
    print('============================================')
    print(f'TRAINING TIME: {runtime}')
    print('============================================')
    return output, test_acc, train_acc, val_acc, runtime


  # Perform Split Conformal Prediction on one given score function
  def split_conformal_prediction(self, score, alpha, calib_idx='calib_idx', test_idx='test_idx'):
      n_calib = len(self.split[calib_idx])

      # 1: get conformal scores
      cal_labels = self.data.y[self.split[calib_idx]].cpu()
      cal_scores_allLabels = score.calculate_score(self.model_output)[self.split[calib_idx]]
      cal_scores = cal_scores_allLabels[np.arange(n_calib), cal_labels]

      # 2: get adjusted quantile
      q_level = np.ceil((n_calib+1)*(1-alpha))/n_calib
      qhat = torch.quantile(cal_scores, q_level, interpolation='higher').cpu()
      
      # 3: form prediction sets
      test_scores = score.calculate_score(self.model_output)[self.split[test_idx]]
      prediction_sets = (test_scores <= qhat).cpu()

      return prediction_sets, qhat


  # Perform Split Conformal Prediction on multiple alpha and score functions
  def evaluate_conformal_prediction(self, scores_dict, alpha_list, save_dir=None):
      if save_dir:
            current_model = copy.deepcopy(self.model).to(self.device)
            model_name = f'modelDict_SCP.pt'
            model_name = os.path.join(save_dir, model_name)
            #print(f'Read out model from path: {model_name}')
            current_model.load_state_dict(torch.load(model_name, weights_only=True))
            current_model.eval()
            self.model_output = current_model(self.data.x, self.data.edge_index).detach().cpu()

      # Dictionaries to store results for each alpha and conformal score
      qhat_dict_allAlpha = {alpha: {score_name: [] for score_name in scores_dict.keys()} for alpha in alpha_list}
      prediction_sets_allAlpha = {alpha: {score_name: [] for score_name in scores_dict.keys()} for alpha in alpha_list}

      print("Start evaluating Split Conformal Prediction...")
      for alpha in alpha_list:
          for score_name, score in scores_dict.items():
              prediction_sets, qhat = self.split_conformal_prediction(score, alpha, calib_idx='calib_idx', test_idx='test_idx')
              qhat_dict_allAlpha[alpha][score_name] = float(qhat.detach())
              prediction_sets_allAlpha[alpha][score_name] = prediction_sets

      return prediction_sets_allAlpha, qhat_dict_allAlpha

