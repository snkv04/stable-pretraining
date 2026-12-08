"""Poly-View Contrastive Learning.

Generalizes two-view contrastive learning to M > 2 augmented views per sample,
contrasting all views of the same instance jointly.

References:
    Shidani, Hjelm, Ramapuram, Webb, Dhekane, Busbridge. "Poly-View
    Contrastive Learning." ICLR 2024.
    https://arxiv.org/abs/2403.05490

Example::

    import torch
    from stable_pretraining.methods import PolyView

    model = PolyView(encoder_name="vit_small_patch16_224", loss="geometric")
    batch = {
        "views": [
            {"image": torch.randn(64, 3, 224, 224), "label": torch.zeros(64)}
            for _ in range(4)
        ]
    }
    out = model(batch, stage="fit")
    out["loss"].backward()
"""

from typing import Any, Literal, Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.forward import poly_view
from stable_pretraining.losses import PVCLoss, SufficientStatisticsLoss
from stable_pretraining.methods.simclr import SimCLR


class PolyView(SimCLR):
    """Poly-View contrastive learning with M views per sample.

    Reuses SimCLR's backbone and projector and swaps NT-Xent for a poly-view
    loss. With two views every loss reduces to SimCLR's NT-Xent.

    All views are encoded in one backbone call, so BatchNorm normalizes over
    all ``M * B`` views together, as in SimCLR's `reference implementation
    <https://github.com/google-research/simclr/blob/master/tf2/model.py>`_.
    :class:`SimCLR` encodes each view separately, so with two views the two
    classes give the same results only for backbones and projectors without
    BatchNorm.

    Args:
        encoder_name: timm model name or a pre-instantiated ``nn.Module``
            returning a ``[B, D]`` tensor.
        projector_dims: Hidden + output dimensions of the MLP projector.
        temperature: Contrastive temperature.
        loss: ``"geometric"`` or ``"arithmetic"`` for :class:`PVCLoss` with that
            aggregation, or ``"sufficient_statistics"`` for
            :class:`SufficientStatisticsLoss`.
        low_resolution: Adapt the first conv for 32x32 inputs (CIFAR-style).
        pretrained: Load pretrained timm weights for the encoder.
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 256),
        temperature: float = 0.1,
        loss: Literal["geometric", "arithmetic", "sufficient_statistics"] = "geometric",
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__(
            encoder_name=encoder_name,
            projector_dims=projector_dims,
            temperature=temperature,
            low_resolution=low_resolution,
            pretrained=pretrained,
        )
        del self.simclr_loss
        if loss == "sufficient_statistics":
            self.poly_view_loss = SufficientStatisticsLoss(temperature=temperature)
        else:
            self.poly_view_loss = PVCLoss(temperature=temperature, aggregation=loss)

    def forward(self, batch: dict[str, Any], stage: str) -> dict[str, torch.Tensor]:
        """Run :func:`stable_pretraining.forward.poly_view` on this module.

        Args:
            batch: ``M >= 2`` views (``{"views": [...]}`` or a dict of named
                views, each ``{"image": [B, C, H, W], "label": [B]}``) for
                training, or a single ``{"image", "label"}`` dict for evaluation.
            stage: Training stage (``"fit"``, ``"validate"``, ``"test"`` or
                ``"predict"``).

        Returns:
            dict: ``"embedding"`` (``[M * B, D]``, view-major, or ``[B, D]`` for
            a single view), ``"label"`` if present, and ``"loss"`` in training
            mode.
        """
        return poly_view(self, batch, stage)
