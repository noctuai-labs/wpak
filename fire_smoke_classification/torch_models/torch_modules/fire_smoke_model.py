from typing import Tuple

import torch

from fire_smoke_classification.torch_models.torch_modules.gwap import Gwap


class FireAndSmokeModel(torch.nn.Module):
    """Builds GWAP Fire and Smoke classifier based on provided backbone."""

    def __init__(
        self,
        backbone: torch.nn.Module,
        num_classes: int,
    ):
        super().__init__()
        self.backbone = backbone

        self.num_conv_channels = self.get_num_channels()
        self.gwap = Gwap(num_conv_channels=self.num_conv_channels)
        self.classifier = torch.nn.Conv2d(in_channels=self.num_conv_channels, out_channels=num_classes,
                                          kernel_size=(1, 1))

    def get_num_channels(self) -> Tuple[int, int]:
        noise = torch.randn((1, 3, 224, 224))
        out = self.backbone(noise)
        num_conv_channels = out.shape[1]
        return num_conv_channels

    def forward(self, x):
        features = self.backbone(x) #1, 1280, 7, 7
        weighted_features = self.gwap(features) #1, 1280, 7, 7
        map_results = self.classifier(weighted_features) #1, 2, 7, 7
        output = torch.sum(torch.sum(map_results, 3), 2) #1, 2
        return output, torch.sum(torch.sum(weighted_features, 3), 2), map_results
