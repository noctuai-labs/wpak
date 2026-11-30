import torch
import torchvision


class BackboneFactory:
    """Creates backbone for feature extraction / fine tuning. """

    @classmethod
    def get(cls, backbone_key: str, pretrained: bool = True):
        all_backbones = {
            # Todo: add more backbones
            "mobilenet_v2": cls.get_mobilenet_v2_backbone,
            "mobilenet_v3_small": cls.get_mobilenet_v3_small_backbone,
            "mobilenet_v3_large": cls.get_mobilenet_v3_large_backbone,
            "efficient_net_b0": cls.get_efficient_net_b0_backbone,
            "efficient_net_b1": cls.get_efficient_net_b1_backbone,
            "efficient_net_b2": cls.get_efficient_net_b2_backbone,
        }

        return all_backbones[backbone_key](pretrained)

    @staticmethod
    def get_mobilenet_v2_backbone(pretrained: bool) -> torch.nn.Module:
        backbone = torchvision.models.mobilenet_v2(pretrained=pretrained)
        return backbone.features

    @staticmethod
    def get_mobilenet_v3_small_backbone(pretrained: bool) -> torch.nn.Module:
        backbone = torchvision.models.mobilenet_v3_small(pretrained=pretrained)
        return backbone.features

    @staticmethod
    def get_efficient_net_b0_backbone(pretrained: bool) -> torch.nn.Module:
        # https://github.com/rwightman/gen-efficientnet-pytorch/issues/13#issuecomment-550009556
        backbone = torch.hub.load(
            'rwightman/gen-efficientnet-pytorch',
            'efficientnet_b0',
            pretrained=pretrained,
        )
        return torch.nn.Sequential(*list(backbone.as_sequential())[:-4])

    @staticmethod
    def get_efficient_net_b1_backbone(pretrained: bool) -> torch.nn.Module:
        backbone = torch.hub.load(
            'rwightman/gen-efficientnet-pytorch',
            'efficientnet_b1',
            pretrained=pretrained,
        )
        return torch.nn.Sequential(*list(backbone.as_sequential())[:-4])

    @staticmethod
    def get_efficient_net_b2_backbone(pretrained: bool) -> torch.nn.Module:
        backbone = torch.hub.load(
            'rwightman/gen-efficientnet-pytorch',
            'efficientnet_b2',
            pretrained=pretrained,
        )
        return torch.nn.Sequential(*list(backbone.as_sequential())[:-4])

    @staticmethod
    def get_mobilenet_v3_large_backbone(pretrained: bool) -> torch.nn.Module:
        backbone = torchvision.models.mobilenet_v3_large(pretrained=pretrained)
        return backbone.features
