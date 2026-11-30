from root import DEVICE
from PIL import Image
import torch
import numpy as np
from data_structures.wpak_dataclasses import DangerousIncidentObject, AnomalySuspectObject, SpecificModelProcessorInput
from typing import List
import cv2 as cv
from dotmap import DotMap
from fire_smoke_classification.torch_models.backbone_factory import BackboneFactory
from fire_smoke_classification.torch_models.feature_extractor_factory import FeatureExtractorFactory
from fire_smoke_classification.torch_models.torch_modules.fire_smoke_model import FireAndSmokeModel
from fire_smoke_classification.torch_models.torch_modules.hr_cam_fire_smoke_model import HrCamFireAndSmokeModel
from fire_smoke_classification.torch_models.torch_modules.fpn_fire_smoke_model import FPNFireAndSmokeModel

from fire_smoke_classification.utils.utils import get_frame_transform
from specific_models_processors.base_specific_model_processor import BaseSpecificModelProcessor


class FireAndSmokeSpecificModelProcessor(BaseSpecificModelProcessor):

    def __init__(self, config: DotMap):
        super().__init__(config)
        self.batch_size = config.batch_size

        self.frame_transform = get_frame_transform(target_size=config.target_size)
        self.model = self._get_model(backbone_name=config.backbone_name, model_kind=config.model_kind,
                                     model_weights_path=config.model_weights_path,
                                     hrcam_or_fpn_model_features_names_list=config.hrcam_or_fpn_model_features_names_list,
                                     num_classes=config.num_classes)
        self.model.to(DEVICE)
        self.model.eval()

    def run(self, input: SpecificModelProcessorInput) -> List[DangerousIncidentObject]:
        dangerous_event_objects = []
        frames_list = input.model_inputs
        for batch_beginning_num in range(0, len(frames_list), self.batch_size):
            batch_inputs = []
            for frame in frames_list[batch_beginning_num: batch_beginning_num + self.batch_size]:
                transformed_frame = self.frame_transform(Image.fromarray(cv.cvtColor(np.array(frame), cv.COLOR_RGB2BGR))).to(DEVICE)
                batch_inputs.append(transformed_frame)
            batch_tensor = torch.stack(batch_inputs, 0)
            batch_logits, _, _ = self.model(batch_tensor)
            batch_probabilities = torch.sigmoid(batch_logits).detach().cpu().numpy()
            for probabilities_num, probabilities in enumerate(batch_probabilities):
                yolo_ann = input.filtered_detector_output[batch_beginning_num + probabilities_num]
                dangerous_event_object = DangerousIncidentObject(yolo_ann=yolo_ann,
                                                                 specific_model_processor_name=self.processor_name,
                                                                 probabilities=probabilities)
                dangerous_event_objects.append(dangerous_event_object)
        return dangerous_event_objects

    @staticmethod
    def _get_model(backbone_name: str, model_kind: str, model_weights_path: str,
                   hrcam_or_fpn_model_features_names_list: List[str] = None,
                   num_classes=2) -> torch.nn.Module:
        backbone = BackboneFactory.get(backbone_name, pretrained=False)
        if model_kind == 'hrcam':
            feature_extractor = FeatureExtractorFactory.get(backbone, hrcam_or_fpn_model_features_names_list)
            model = HrCamFireAndSmokeModel(
                feature_extractor=feature_extractor,
                num_classes=num_classes,
            )
        elif model_kind == 'fpn':
            feature_extractor = FeatureExtractorFactory.get(backbone, hrcam_or_fpn_model_features_names_list)
            model = FPNFireAndSmokeModel(
                feature_extractor=feature_extractor,
                num_classes=num_classes,
            )
        else:
            model = FireAndSmokeModel(
                backbone=backbone,
                num_classes=num_classes
            )

        model.load_state_dict(torch.load(model_weights_path))
        return model
