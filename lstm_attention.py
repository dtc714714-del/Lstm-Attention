"""LSTM with spatial scale attention for four-hourly water quality prediction."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

__author__ = "TianchiDuan"


@dataclass(frozen=True)
class ModelConfig:
    """Feature order and layer dimensions used in the three regional models."""

    dynamic_input_order: tuple[str, ...] = (
        "Precipitation", "Evaporation", "AirTemperature", "WaterTemperature", "Runoff",
    )
    static_features: tuple[str, ...] = (
        "Cropland", "Forest", "Grassland", "Water", "Built-up", "GDP", "Population",
    )
    lstm_hidden_size: int = 32
    lstm_layers: int = 1
    spatial_hidden_size: int = 16
    spatial_dim: int = 16
    attention_hidden_size: int = 16
    fusion_hidden_size: int = 32
    dropout: float = 0.1


class TemporalEncoder(nn.Module):
    """Encode the hydrometeorological sequence at a monitoring station."""

    def __init__(
        self, input_size: int, hidden_size: int, num_layers: int, dropout: float
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x_dynamic: Tensor) -> Tensor:
        sequence, _ = self.lstm(x_dynamic)
        return sequence[:, -1, :]


class SharedSpatialEncoder(nn.Module):
    """Map the attributes at each buffer radius into the same feature space."""

    def __init__(
        self, input_size: int, hidden_size: int, spatial_dim: int, dropout: float
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, spatial_dim),
        )

    def forward(self, attributes: Tensor) -> Tensor:
        return self.net(attributes)


class ScaleAttention(nn.Module):
    """Score each buffer with a shared network and pool its embedding by weight."""

    def __init__(self, spatial_dim: int, attention_hidden_size: int) -> None:
        super().__init__()
        self.score_net = nn.Sequential(
            nn.Linear(spatial_dim, attention_hidden_size),
            nn.Tanh(),
            nn.Linear(attention_hidden_size, 1, bias=False),
        )

    def forward(self, spatial_embeddings: Tensor) -> tuple[Tensor, Tensor]:
        scores = self.score_net(spatial_embeddings).squeeze(-1)
        weights = torch.softmax(scores, dim=1)  # Normalize across buffer radii.
        pooled = torch.sum(weights.unsqueeze(-1) * spatial_embeddings, dim=1)
        return weights, pooled


class MultiScaleSpatialAttentionLSTM(nn.Module):
    """Predict the next water quality index (WQI) from weather, runoff and site attributes.

    The study used 18 consecutive 4-hour time steps. The dynamic input has shape
    (batch, time, 5), ordered from oldest to newest. Each site's 500-, 1,000-
    and 2,000-m buffers supply separate (batch, 7) tensors, with columns in
    the order specified by ModelConfig. Inputs are standardized before use.
    The output has shape (batch,) and is on the scale of the training target.
    """

    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.temporal_encoder = TemporalEncoder(
            len(config.dynamic_input_order), config.lstm_hidden_size,
            config.lstm_layers, config.dropout,
        )
        self.spatial_encoder = SharedSpatialEncoder(
            len(config.static_features), config.spatial_hidden_size,
            config.spatial_dim, config.dropout,
        )
        self.scale_attention = ScaleAttention(config.spatial_dim, config.attention_hidden_size)
        self.regression_head = nn.Sequential(
            nn.Linear(config.lstm_hidden_size + config.spatial_dim, config.fusion_hidden_size),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.fusion_hidden_size, 1),
        )

    def encode_spatial(
        self, z500: Tensor, z1000: Tensor, z2000: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        e500 = self.spatial_encoder(z500)
        e1000 = self.spatial_encoder(z1000)
        e2000 = self.spatial_encoder(z2000)
        embeddings = torch.stack((e500, e1000, e2000), dim=1)
        weights, pooled = self.scale_attention(embeddings)
        return e500, e1000, e2000, weights, pooled

    def compute_attention(self, z500: Tensor, z1000: Tensor, z2000: Tensor) -> Tensor:
        """Return each site's weights in radius order: 500, 1,000 and 2,000 m."""
        _, _, _, weights, _ = self.encode_spatial(z500, z1000, z2000)
        return weights

    def forward(
        self,
        x_dynamic: Tensor,
        z500: Tensor,
        z1000: Tensor,
        z2000: Tensor,
        return_debug: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """Return a WQI prediction per sample and, optionally, the intermediate tensors."""
        temporal = self.temporal_encoder(x_dynamic)
        e500, e1000, e2000, weights, spatial = self.encode_spatial(z500, z1000, z2000)
        fused = torch.cat((temporal, spatial), dim=1)
        prediction = self.regression_head(fused).squeeze(-1)

        if return_debug:
            return prediction, {
                "h_dynamic": temporal,
                "e500": e500,
                "e1000": e1000,
                "e2000": e2000,
                "attention_weights": weights,
                "spatial_representation": spatial,
                "fusion_feature": fused,
                "prediction": prediction,
            }
        return prediction
