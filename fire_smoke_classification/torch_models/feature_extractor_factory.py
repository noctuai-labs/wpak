import torch
from torchvision.models.feature_extraction import create_feature_extractor
from typing import List


class FeatureExtractorFactory:
    """Creates backbone for feature extraction / fine tuning. """

    @classmethod
    def get(cls, model: torch.nn.Module, feature_node_names: List[str]):
        feature_extractor = FeatureExtractorWrapper(create_feature_extractor(model, return_nodes=feature_node_names))
        return feature_extractor


class FeatureExtractorWrapper(torch.nn.Module):
    """Wrap torch.nn.Module so it outputs tensor and not Dict[str, Tensor]."""

    def __init__(self, feature_extractor) -> None:
        super().__init__()
        self.feature_extractor = feature_extractor

    def forward(self, x):  # Assume single output here
        """Run inference on inputs."""
        return list(self.feature_extractor(x).values())
