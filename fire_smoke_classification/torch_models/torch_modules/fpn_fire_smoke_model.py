from typing import Tuple, List

import torch

from fire_smoke_classification.torch_models.torch_modules.gwap import Gwap


class FPNFireAndSmokeModel(torch.nn.Module):
    """Builds GWAP Fire and Smoke classifier based on provided backbone."""

    def __init__(
        self,
        feature_extractor: torch.nn.Module,
        num_classes: int,
    ):
        super().__init__()
        self.feature_extractor = feature_extractor

        self.num_conv_channels_list = self.get_num_channels()
        consecutive_upsampling_scale_factors, max_upsampling_scale_factors = self.get_upsampling_scale_factors()
        self.upsampling_list = torch.nn.ModuleList([torch.nn.Upsample(scale_factor=scale_factor) for scale_factor in
                                                    consecutive_upsampling_scale_factors])
        self.max_upsampling_list = torch.nn.ModuleList([torch.nn.Upsample(scale_factor=scale_factor) for scale_factor in
                                                        max_upsampling_scale_factors])
        self.gwaps = torch.nn.ModuleList([Gwap(num_conv_channels=num_conv_channels) for num_conv_channels in
                                          self.num_conv_channels_list])
        self.classifiers = torch.nn.ModuleList([torch.nn.Conv2d(in_channels=sum(self.num_conv_channels_list[i:]),
                                                                out_channels=num_classes, kernel_size=(1, 1)) for i in
                                                range(len(self.num_conv_channels_list))])
        self.weighted_sum_of_outputs = torch.nn.Linear(len(self.num_conv_channels_list), 1, bias=False)

    def get_num_channels(self) -> List[int]:
        noise = torch.randn((1, 3, 224, 224))
        features_list = self.feature_extractor(noise)
        num_conv_channels_list = []
        for feature in features_list:
            num_conv_channels_list.append(feature.shape[1])
        return num_conv_channels_list

    def get_upsampling_scale_factors(self):
        noise = torch.randn((1, 3, 224, 224))
        features_list = self.feature_extractor(noise)
        features_resolutions = []
        for feature in features_list:
            features_resolutions.append(feature.shape[2])
        max_resolution = max(features_resolutions)
        consecutive_upsampling_scale_factors = [features_resolutions[max(i-1, 0)] // resolution for i, resolution in
                                                enumerate(features_resolutions)]
        max_upsampling_scale_factors = [max_resolution // resolution for i, resolution in
                                        enumerate(features_resolutions)]

        return consecutive_upsampling_scale_factors, max_upsampling_scale_factors

    def forward(self, x):
        features_list = self.feature_extractor(x)
        num_features = len(features_list)
        weighted_features = []
        last_weighted_feature = self.gwaps[num_features-1](features_list[num_features-1])
        weighted_features.append(last_weighted_feature)
        last_upsampled_feature = self.upsampling_list[num_features-1](last_weighted_feature)
        for i in range(1, num_features):
            last_weighted_feature = (torch.cat([last_upsampled_feature,
                                                self.gwaps[num_features-1-i](features_list[num_features-1-i])], dim=1))
            # print(f'{i}th last weighted feature size: ', last_weighted_feature.size())
            last_upsampled_feature = self.upsampling_list[num_features-1-i](last_weighted_feature)
            weighted_features.append(last_weighted_feature)
        weighted_features.reverse()
        map_results_list = [self.classifiers[i](weighted_feature) for i, weighted_feature in
                            enumerate(weighted_features)]
        upsampled_map_results_list = [self.max_upsampling_list[i](map_result) for i, map_result
                                      in enumerate(map_results_list)]
        map_results = torch.squeeze(self.weighted_sum_of_outputs(torch.stack(upsampled_map_results_list, dim=-1)), -1)
        output = torch.sum(torch.sum(map_results, 3), 2)

        # map_results = map_results_list[0]
        # output = torch.sum(torch.sum(map_results, 3), 2)

        return output, torch.sum(torch.sum(weighted_features[-1], 3), 2), map_results
