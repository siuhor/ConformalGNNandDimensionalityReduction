import torch
from torch_geometric.datasets import Planetoid, CitationFull, CoraFull, Amazon
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import degree
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def pca_reduce_features(x, n_components, return_explained_variance=False):
  if n_components <= 0:
    raise ValueError(f'n_components must be positive, got {n_components}')

  n_components = min(int(n_components), x.shape[0], x.shape[1])
  centered = (x - x.mean(dim=0, keepdim=True)).float()
  _, singular_values, components = torch.linalg.svd(centered, full_matrices=False)
  total_variance = torch.sum(singular_values.square())
  if total_variance == 0:
    explained_variance_ratio = torch.zeros_like(singular_values[:n_components])
  else:
    explained_variance_ratio = (
      singular_values[:n_components].square() / total_variance
    )
  reduced_features = centered @ components[:n_components].T
  if return_explained_variance:
    return reduced_features, explained_variance_ratio
  return reduced_features

# Load dataset
def load_dataset(
  dataset_name,
  root='data',
  verbose=True,
  pca_components=None,
  normalize_features=True,
):
    if dataset_name in ['Cora', 'CiteSeer', 'PubMed']:
        transform = NormalizeFeatures() if normalize_features else None
        dataset = Planetoid(
            root=root,
            name=dataset_name,
            split='random',
            transform=transform,
        )
    elif dataset_name == 'CoraML':
        dataset = CitationFull(root=root, name='Cora_ML')
    elif dataset_name == 'CoraFull':
        transform = NormalizeFeatures() if normalize_features else None
        dataset = CoraFull(root=root, transform=transform)
    elif dataset_name in ['Computers', 'Photo']:
        transform = NormalizeFeatures() if normalize_features else None
        dataset = Amazon(root=root, name=dataset_name, transform=transform)
    else:
        raise ValueError(
            f"Dataset {dataset_name} not supported. Only allow Cora, CiteSeer, "
            "PubMed, CoraFull, Computers, Photo."
        )

    data = dataset[0]

    if pca_components is not None:
      data.x, data.pca_explained_variance_ratio = pca_reduce_features(
        data.x, pca_components, return_explained_variance=True
      )
      data.num_features = data.x.shape[1]

    if verbose:
        print('======================')
        print(f'Dataset: {dataset}')
        print('======================')
        print(f'Number of graphs: {len(dataset)}')
        print(f'Number of nodes: {data.num_nodes}')
        print(f'Number of features (original): {dataset.num_features}')
        print(f'Number of features (reduced): {data.num_features}')
        print(f'Number of classes: {dataset.num_classes}')
        print(f'Number of edges: {data.num_edges}')
        print('======================')
        print(f"Has self-loops: {data.has_self_loops()}")
        print(f"Is undirected: {data.is_undirected()}")

    return dataset, data


""" Functions that split the data randomly """
# Split the dataset into train, val and test ratio
def split_data(data, train_ratio=0.25, val_ratio=0.25):

    assert train_ratio + val_ratio < 1.0

    # Number of nodes needed
    num_nodes = data.num_nodes
    n_train = int(train_ratio * num_nodes)
    n_val = int(val_ratio * num_nodes)
    n_test = num_nodes - (n_train + n_val)

    # Shuffle them data
    all_indices = np.arange(num_nodes)
    np.random.shuffle(all_indices)

    # Split the data according to number of nodes needed
    split = {
            'train_idx': all_indices[:n_train].tolist(),
            'val_idx': all_indices[n_train:n_train + n_val].tolist(),
            'test_idx': all_indices[-n_test:].tolist(),
        }
    print('======================')
    print('Split data into train, validation and test nodes')
    print('======================')
    print(f'Number of train nodes: {len(split["train_idx"])}')
    print(f'Number of validation nodes: {len(split["val_idx"])}')
    print(f'Number of test nodes: {len(split["test_idx"])}')

    return split


# Split the previous test data randomly into test and calib data
def split_calib_data_random(
    split, calib_ratio, idx_name='test_idx', calib_size=None, test_size=None
):
  data_idx = list(split[idx_name])

  # Number of nodes needed
  num_nodes = len(data_idx)
  n_calib = int(calib_ratio * num_nodes) if calib_size is None else calib_size
  if not 0 <= n_calib <= num_nodes:
    raise ValueError(f'calib_size must be between 0 and {num_nodes}, got {n_calib}')
  if test_size is not None and not 0 <= test_size <= num_nodes - n_calib:
    raise ValueError(
      f'test_size must be between 0 and {num_nodes - n_calib}, got {test_size}'
    )

  # Shuffle them data
  np.random.shuffle(data_idx)

  new_split = split.copy()
  new_split['calib_idx'] = data_idx[:n_calib]
  remaining_idx = data_idx[n_calib:]
  if test_size is None:
    new_split[idx_name] = remaining_idx
  else:
    new_split[idx_name] = remaining_idx[:test_size]
    new_split['unused_idx'] = remaining_idx[test_size:]

  #splits_df.to_pickle("cora_splits_df.pkl")

  print('======================')
  print(f'Split {idx_name} into calib_idx and {idx_name}')
  print('======================')
  print(f'Number of calib_idx nodes: {len(new_split["calib_idx"])}')
  print(f'Number of {idx_name} nodes: {len(new_split[idx_name])}')
  if test_size is not None:
    print(f'Number of unused nodes: {len(new_split["unused_idx"])}')

  return new_split

def get_ratio_node_adjacent_to(data, from_idx, to_idx):

    num_adj_to_train = [len(list(set(data.edge_index[1, data.edge_index[0] == idx].tolist()).intersection(to_idx))) for idx in from_idx]
    num_adj_to_train = torch.tensor(num_adj_to_train)

    degrees = degree(data.edge_index[0], data.num_nodes)
    deg_from = degrees[from_idx].clamp(min=1)

    adj_to_ratio = num_adj_to_train/deg_from.float()

    return adj_to_ratio

# Plot the distribution of the class labels
def plot_class_distribution(data, split, idx):
  count = np.array(np.unique(data.y[split[idx]], return_counts=True))
  print(f"Distribution of y-labels in {idx}: {count.T}")

  plt.figure()
  plt.bar(count[0], count[1])
  plt.xlabel("Class labels")
  plt.ylabel("Counts")
  plt.title(f"Distribution of y-labels in {idx}")
  plt.show()