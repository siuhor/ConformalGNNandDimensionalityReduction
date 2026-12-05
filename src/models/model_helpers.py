""" Model Training and Testing """

import os
import copy
from pyexpat import model
import torch
import torch.nn.functional as F

def train(model, data, split, optimizer, epochs, criterion, verbose=True, patience=10, min_delta=0):
      #print("### Training: Start")
      #print(f"Number of training data: {len(split['train_idx'])}")

      best_val_loss = float('inf')
      patience_counter = 0
      best_model_state = None

      for epoch in range(epochs):
            # Training
            model.train()
            optimizer.zero_grad()
            out = model(data.x, data.edge_index)
            loss = criterion(out[split['train_idx']], data.y[split['train_idx']])
            loss.backward()
            optimizer.step()

            # Validation
            model.eval()
            with torch.no_grad():
                out = model(data.x, data.edge_index)
                val_loss = criterion(
                    out[split['val_idx']],
                    data.y[split['val_idx']]
                )
                val_pred = out[split['val_idx']].argmax(dim=1)
                val_acc = (val_pred == data.y[split['val_idx']]).float().mean().item()
                #print(f'Epoch: {epoch:03d}, Train Loss: {loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')

            # Early Stopping
            if val_loss.item() < best_val_loss - min_delta:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = copy.deepcopy(model.state_dict())            
            else:
                patience_counter += 1

            if verbose:
              print(f'Epoch: {epoch:03d}, Train Loss: {loss:.4f}')

            if patience is not None and patience_counter >= patience:
              print(f"Early stopping at epoch {epoch}")
              break

      if best_model_state is not None:
          model.load_state_dict(best_model_state)

      model.eval()
      with torch.no_grad():
            out = model(data.x, data.edge_index)
      #print("### Training: End, ", f'Val Acc: {val_acc:.4f}')
      return out, loss

def get_embeddings(model, data):
    model.eval()
    with torch.no_grad():
        return model.no_last_layer(data.x, data.edge_index)
    

def load_model(device, model, idx, y, model_dict):
      current_model = copy.deepcopy(model).to(device)
      model_name = f'modelDict_testidx_{idx}_y_{y}.pt'
      if (isinstance(model_dict, str)):
          model_name = os.path.join(model_dict, model_name)
          #print(f'\nRead out model from path: {model_name}')
          current_model.load_state_dict(torch.load(model_name, weights_only=True))
      else:
          #print(f'\nRead out: {model_name}')
          current_model.load_state_dict(model_dict[model_name])
      current_model.eval()
      return current_model