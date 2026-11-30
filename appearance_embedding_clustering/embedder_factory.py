import torchvision.models as models
from torch import nn


class EmbeddingModelFactory:
    """Contains all the logic for backbone initialisation and weights download."""

    MODEL_KWARGS = {}
    MODELS = {
        # 'resnet50': models.resnet50,  # resnet includes avgpooling inside architecture so must be treated a bit differently than mobilenet which doesnt include it
        'mobilenetv2': models.mobilenet_v2,
    }

    @classmethod
    def get(cls, model_key, no_layers_to_cut_from_backbone: int = 0):  # , input_shape: Tuple[int, int, int]):
        """Returns backbone based on provided key."""

        model = cls.MODELS[model_key](**cls.MODEL_KWARGS)
        backbone_modules = list(model.children())[0]
        backbone_modules = list(backbone_modules.children())

        head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        if no_layers_to_cut_from_backbone > 0:
            feature_extractor = nn.Sequential(*backbone_modules[:-no_layers_to_cut_from_backbone], head)
        else:
            feature_extractor = nn.Sequential(*backbone_modules, head)

        return feature_extractor.eval()
