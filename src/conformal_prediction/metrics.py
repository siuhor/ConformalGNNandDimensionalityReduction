""" Some metrics evaluating a list of prediction sets """
import torch
import numpy as np

def plot_histogram_set_size(prediction_sets, title):
    prediction_set_sizes, average_set_size, max_size, min_size = get_prediction_set_sizes(prediction_sets)

    plt.figure(figsize=(4, 4))
    plt.hist(prediction_set_sizes, bins=range(1, max_size + 2), align='left', rwidth=0.6)
    plt.axvline(average_set_size, color='k', linestyle='dashed', linewidth=1)
    min_ylim, max_ylim = plt.ylim()
    plt.text(average_set_size, max_ylim*0.9, 'Mean: {:.2f}'.format(average_set_size), color='k')

    plt.title(title)
    plt.xlabel('Size of Prediction Set')
    plt.ylabel('#')
    plt.show()

    return prediction_set_sizes

def get_prediction_set_sizes(prediction_sets, verbose=False):
    prediction_set_sizes = torch.sum(prediction_sets, axis=1)
    average_set_size = torch.mean(prediction_set_sizes.type(torch.float32))
    if prediction_set_sizes.numel() == 0:
      max_size = 0
      min_size = 0
    else:
      max_size = torch.max(prediction_set_sizes)
      min_size = torch.min(prediction_set_sizes)

    if verbose:
        print('======================')
        print(f'Prediction Set Size')
        print('======================')
        #print(f"Prediction Set Size: {prediction_set_sizes}")
        print(f"Average Prediction Set Size: {average_set_size}")
        print(f"Max Prediction Set Size: {max_size}")
        print(f"Min Prediction Set Size: {min_size}")
    return prediction_set_sizes, average_set_size, max_size, min_size

def get_prediction_set_sizes_per_label(prediction_sets, data, data_split, split_idx='test_idx', verbose=False):
    if verbose:
        print('======================')
        print(f'Prediction Set Size per label')
        print('======================')
    possible_y_values = torch.unique(data.y).cpu()
    prediction_set_size_per_label = []
    prediction_set_size_average_per_label = []
    for y in possible_y_values:
        label_idx = np.where(data.y[data_split[split_idx]].cpu().numpy() == y)[0]
        new_split = dict(data_split)
        new_split[split_idx] = [data_split[split_idx][x] for x in label_idx]
        prediction_set_sizes, average_set_size, max_size, min_size = get_prediction_set_sizes(prediction_sets[label_idx], verbose=False)
        if verbose:
            print(f'Average Prediction Set Size for label {y} ({len(label_idx)} samples): {average_set_size}')
        prediction_set_size_per_label.append(prediction_set_sizes)
        prediction_set_size_average_per_label.append(average_set_size)
    return prediction_set_size_per_label, prediction_set_size_average_per_label

def get_correct_prediction_sets(prediction_sets, data, data_split, split_idx='test_idx', verbose=False):
    correct_predictions_boolean = prediction_sets[np.arange(len(prediction_sets)), data.y[data_split[split_idx]].cpu().numpy()]
    correct_predictions = prediction_sets[correct_predictions_boolean]
    empirical_coverage = torch.mean(correct_predictions_boolean.type(torch.float32))

    if verbose:
        print('======================')
        print(f'Correct Prediction Sets')
        print('======================')
        print(f'Correct Prediction Sets: {len(correct_predictions)}')
        print(f'False Prediction Sets: {len(data_split[split_idx]) - len(correct_predictions)}')
        print(f'Empirical Coverage: {empirical_coverage}')

    return correct_predictions, empirical_coverage

def get_empirical_coverage_per_label(prediction_sets, data, data_split, split_idx='test_idx', verbose=False):
    if (verbose):
        print('======================')
        print(f'Empirical Coverage per label')
        print('======================')

    possible_y_values = torch.unique(data.y).cpu()
    empirical_coverage_per_label = []
    for y in possible_y_values:
        label_idx = np.where(data.y[data_split[split_idx]].cpu().numpy() == y)[0]
        new_split = dict(data_split)
        new_split[split_idx] = [data_split[split_idx][x] for x in label_idx]
        correct_predictions_y, empirical_coverage_y = get_correct_prediction_sets(prediction_sets[label_idx], data, new_split, split_idx, verbose=verbose)
        empirical_coverage_per_label.append(empirical_coverage_y)

    return empirical_coverage_per_label

def plot_empirical_coverage_per_label(title, prediction_sets, data, data_split, split_idx='test_idx', verbose=False):
    plt.figure(figsize=(4, 4))
    empricial_coverage_per_label = get_empirical_coverage_per_label(prediction_sets, data, data_split, split_idx, verbose=verbose)
    plt.bar(range(len(empricial_coverage_per_label)), empricial_coverage_per_label)

    plt.title(title)
    plt.xlabel('Class labels')
    plt.ylabel('Empirical Coverage')
    plt.show()

    return empricial_coverage_per_label

def metric_singleton_hit_ratio(prediction_sets, data, data_split, split_idx='test_idx'):
    prediction_sets = np.array(prediction_sets)
    labels = data.y[data_split[split_idx]].detach().cpu().numpy()
    correct_predictions_sizes = np.sum(prediction_sets[prediction_sets[np.arange(len(prediction_sets)), labels]], axis=1)
    correct_predictions_size_1 = [True if prediction_set_size == 1 else False for prediction_set_size in correct_predictions_sizes ]
    singleton_hit_ratio = np.mean(correct_predictions_size_1)
    return singleton_hit_ratio

def metric_empty_set_ratio(prediction_sets):
    prediction_set_sizes = np.sum(np.array(prediction_sets), axis=1)
    return np.mean(prediction_set_sizes == 0)


from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def visualize_tsne_set_sizes(h, data, prediction_sets, split, title, split_idx='test_idx'):
  # Apply t-SNE
  tsne = TSNE(n_components=2, perplexity=30, n_iter=500)
  tsne_results = tsne.fit_transform(h.cpu().numpy())

  # Define size
  sizes = np.ones(len(data.y)) * 25
  sizes[split[split_idx]] = torch.sum(prediction_sets, axis=1) * 20 + 5 #+10 to show zero sized sets

  # Same color because two plots
  cmap = plt.cm.jet
  norm = plt.Normalize(vmin=data.y.min().item(), vmax=data.y.max().item())

  # Plot the results
  plt.figure(figsize=(10, 8))
  idx_no_test = [x for key, value in split.items() if key != split_idx for x in value]
  scatter = plt.scatter(tsne_results[:, 0][idx_no_test], tsne_results[:, 1][idx_no_test], c=data.y[idx_no_test].cpu().numpy(), cmap=cmap, alpha=0.7, s=sizes[idx_no_test])
  scatter2 = plt.scatter(tsne_results[:, 0][split[split_idx]], tsne_results[:, 1][split[split_idx]], c=data.y[split[split_idx]].cpu().numpy(), cmap=cmap, norm=norm, alpha=0.7, s=sizes[split[split_idx]], edgecolors="black",
      linewidths=1.5)
  plt.legend(*scatter.legend_elements(), title="Labels")
  plt.title(title)
  plt.xlabel('t-SNE feature 1')
  plt.ylabel('t-SNE feature 2')
  plt.show()

def get_idx_small(prediction_sets, threshold = 3):
  set_sizes = torch.sum(prediction_sets, axis=1)
  small_sets = set_sizes <= threshold
  idx_small= small_sets.nonzero().squeeze(1)
  return idx_small

def get_idx_big(prediction_sets, threshold = 5):
  set_sizes = torch.sum(prediction_sets, axis=1)
  big_sets = set_sizes >= threshold
  idx_big = big_sets.nonzero().squeeze(1)
  return idx_big