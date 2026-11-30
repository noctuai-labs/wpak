from typing import Tuple

import torch

from fire_smoke_classification.torch_models.torch_modules.gwap import Gwap


class HrCamFireAndSmokeModel(torch.nn.Module):
    """Builds GWAP Fire and Smoke classifier based on provided backbone."""

    def __init__(
        self,
        feature_extractor: torch.nn.Module,
        num_classes: int,
    ):
        super().__init__()
        self.feature_extractor = feature_extractor

        self.num_conv_channels = self.get_num_channels()
        upsampling_scale_factors = self.get_upsampling_scale_factors()
        self.upsampling_list = [torch.nn.Upsample(scale_factor=scale_factor) for scale_factor in upsampling_scale_factors]
        self.gwap = Gwap(num_conv_channels=self.num_conv_channels)
        self.classifier = torch.nn.Conv2d(in_channels=self.num_conv_channels, out_channels=num_classes,
                                          kernel_size=(1, 1))

    def get_num_channels(self) -> int:
        noise = torch.randn((1, 3, 224, 224))
        features_list = self.feature_extractor(noise)
        num_conv_channels = 0
        for feature in features_list:
            num_conv_channels += feature.shape[1]
        return num_conv_channels

    def get_upsampling_scale_factors(self):
        noise = torch.randn((1, 3, 224, 224))
        features_list = self.feature_extractor(noise)
        features_resolutions = []
        for feature in features_list:
            features_resolutions.append(feature.shape[2])
        max_resolution = max(features_resolutions)
        upsampling_scale_factors = [max_resolution // resolution for resolution in features_resolutions]
        return upsampling_scale_factors

    def forward(self, x):
        features_list = self.feature_extractor(x)
        unpooled_features_list = [self.upsampling_list[i](feature) for i, feature in enumerate(features_list)]
        features = torch.cat(unpooled_features_list, dim=1)
        weighted_features = self.gwap(features)
        map_results = self.classifier(weighted_features)
        output = torch.sum(torch.sum(map_results, 3), 2)
        return output, torch.sum(torch.sum(weighted_features, 3), 2), map_results