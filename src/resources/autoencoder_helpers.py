import copy

import torch
from torch import nn

from models.autoencoder import FeatureAutoencoder


def train_feature_autoencoder(
    x,
    latent_dim=100,
    hidden_dim=1024,
    dropout=0.0,
    epochs=2500,
    learning_rate=1e-3,
    weight_decay=0.0,
    validation_ratio=0.2,
    patience=5,
    min_delta=1e-7,
    device=None,
    seed=None,
    verbose=False,
    log_every=1,
):
    if x.ndim != 2:
        raise ValueError(f'x must be a two-dimensional matrix, got shape {tuple(x.shape)}')
    if latent_dim <= 0:
        raise ValueError(f'latent_dim must be positive, got {latent_dim}')
    if not 0 < validation_ratio < 1:
        raise ValueError(f'validation_ratio must be between 0 and 1, got {validation_ratio}')
    device = device or x.device
    features = x.float().to(device)
    model = FeatureAutoencoder(
        input_dim=features.shape[1],
        latent_dim=latent_dim,
        hidden_dim=hidden_dim
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)
    indices = torch.randperm(features.shape[0], generator=generator, device="cpu")
    n_validation = max(1, int(round(validation_ratio * features.shape[0])))
    validation_indices = indices[:n_validation].to(device)
    training_indices = indices[n_validation:].to(device)

    criterion = nn.MSELoss()

    best_validation_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    for _ in range(epochs):
        epoch = _ + 1
        model.train()
        optimizer.zero_grad()
        reconstruction = model(features[training_indices])
        training_loss = criterion(reconstruction, features[training_indices])
        training_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_reconstruction = model(features[validation_indices])
            validation_targets = features[validation_indices]
            validation_loss = criterion(validation_reconstruction, validation_targets).item()
            validation_cosine = torch.nn.functional.cosine_similarity(
                validation_reconstruction, validation_targets, dim=1
            ).mean().item()

        if verbose and (epoch == 1 or epoch % log_every == 0):
            print(
                f'Autoencoder epoch {epoch:03d}: '
                f'train MSE={training_loss.item():.6g}, '
                f'validation MSE={validation_loss:.6g}, '
                f'validation cosine={validation_cosine:.4f}'
            )

        if validation_loss < best_validation_loss - min_delta:
            best_validation_loss = validation_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    model.eval()
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    with torch.no_grad():
        encoded_features = model.encode(features)
        reconstruction_loss = criterion(model(features), features).item()

    return model, encoded_features.detach(), reconstruction_loss
