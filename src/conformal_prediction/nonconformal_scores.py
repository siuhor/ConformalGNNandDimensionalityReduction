""" Nonconformal Scores """

import torch

class NonconformalScore:
    def __init__(self, **kwargs):
      self.params = kwargs

    def calculate_score(self, model_output):
        raise NotImplementedError("Subclasses must implement calculate_score()")

class ThresholdPredictionSets(NonconformalScore):
  def calculate_score(self, model_output):
      softmaxes = torch.softmax(model_output, dim=1)
      result = -softmaxes

      return result

# Adapted from https://github.com/soroushzargar/DAPS
class AdaptivePredictionSets(NonconformalScore):
  def calculate_score(self, model_output):
      # Get rank for each label (increasing)
      # ranks[..., i] = rank of label i if we would sort the probabilities by increasing order
      softmaxes = torch.softmax(model_output, dim=1)
      ranks = torch.argsort(torch.argsort(softmaxes, axis=1), axis=1)

      cls_scores = []
      for cls_id in range(softmaxes.shape[1]):
          # Get rank of label cls_id for each sample
          y_rank = ranks[:, cls_id].reshape(-1, 1)

          # Get probability mass of all ranks which are higher than rank of label cls_id
          larger_softmaxes = (softmaxes * ((ranks > y_rank).int())).sum(axis=1)

          # Add current probability with uniform probability
          u_vec = torch.rand_like(softmaxes[:, cls_id])
          cls_result = softmaxes[:, cls_id] * u_vec + larger_softmaxes
          cls_scores.append(cls_result.reshape(-1, 1))

      # Concatenate result of columns/labels
      result = torch.hstack(cls_scores)

      return result

# Adapted from https://github.com/soroushzargar/DAPS
class RegularizedAdaptivePredictionSets(NonconformalScore):
  def __init__(self, lam_reg: float = 0.1, k_reg: float = 3):
      super().__init__(lam_reg=lam_reg, k_reg=k_reg)
      self.lam_reg = lam_reg
      self.k_reg = k_reg

  def calculate_score(self, model_output):
      # Get rank for each label
      # ranks[..., i] = rank of label i if we would sort the probabilities by increasing order
      softmaxes = torch.softmax(model_output, dim=1)
      ranks = torch.argsort(torch.argsort(softmaxes, axis=1), axis=1)

      cls_scores = []
      for cls_id in range(softmaxes.shape[1]):
          # Get rank of label cls_id for for each sample
          y_rank = ranks[:, cls_id].reshape(-1, 1)

          # Get probability mass of all ranks which are higher than rank of label cls_id
          larger_softmaxes = (softmaxes * ((ranks > y_rank).int())).sum(axis=1)
          y_would_size = (ranks >= y_rank).int().sum(axis=1)

          # Add current probability with uniform probability and regularization term
          u_vec = torch.rand_like(softmaxes[:, cls_id])
          reg_term = self.lam_reg * (torch.max(y_would_size - self.k_reg, torch.zeros_like(y_would_size)))
          cls_result = softmaxes[:, cls_id] * u_vec + larger_softmaxes + reg_term
          cls_scores.append(cls_result.reshape(-1, 1))

      # Concatenate result of columns/labels
      result = torch.hstack(cls_scores)

      return result

class DiffusedAdaptivePredictionSets(NonconformalScore):
    """     
    Method: Zargarbashi, Antonelli, Bojchevski (2023), "Conformal Prediction
    Sets for Graph Neural Networks", ICML 2023.
    Adapted from VertexMPTransformation in
    https://github.com/soroushzargar/DAPS (torch-conformal/gnn_cp/cp/graph_transformations.py)
    """
    def __init__(self, neigh_coef, edge_index, n_vertices, NonconformalScore):
        super().__init__(neigh_coef=neigh_coef, edge_index=edge_index, n_vertices=n_vertices, NonconformalScore=NonconformalScore)
        self.neigh_coef = neigh_coef
        self.edge_index = edge_index
        self.n_vertices = n_vertices
        self.NonconformalScore = NonconformalScore

    def calculate_score(self, model_output):
        logits = self.NonconformalScore.calculate_score(model_output)

        device = logits.device
        edge_index = self.edge_index.to(device=device)
        edge_weight = torch.ones(
            edge_index.shape[1], device=device, dtype=logits.dtype
        )
        A = torch.sparse_coo_tensor(
            edge_index,
            edge_weight,
            (self.n_vertices, self.n_vertices),
            device=device,
            dtype=logits.dtype,
        ).coalesce()
        degs = torch.sparse.mm(
            A, torch.ones(self.n_vertices, 1, device=device, dtype=logits.dtype)
        ).squeeze(1)

        aggregated_logits = torch.sparse.mm(A, logits) * (1 / (degs + 1e-10))[:, None]

        res = aggregated_logits * (self.neigh_coef) + logits * (1 - self.neigh_coef)

        return res
