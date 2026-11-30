from root import DEVICE
from typing import List, Tuple, Union
from PIL import Image
import torch
import numpy as np
import cv2 as cv
from dotmap import DotMap

from data_structures.wpak_dataclasses import AnomalySuspectObject, WholeFrameBasedAnomalyModelProcessorInput, SpecificModelsInputs, ObjYoloAnn
from anomaly_models_processors.base_anomaly_model_processor import BaseAnomalyModelProcessor

from fire_smoke_classification.torch_models.backbone_factory import BackboneFactory
from fire_smoke_classification.torch_models.feature_extractor_factory import FeatureExtractorFactory
from fire_smoke_classification.torch_models.torch_modules.fire_smoke_model import FireAndSmokeModel
from fire_smoke_classification.torch_models.torch_modules.hr_cam_fire_smoke_model import HrCamFireAndSmokeModel
from fire_smoke_classification.torch_models.torch_modules.fpn_fire_smoke_model import FPNFireAndSmokeModel
from fire_smoke_classification.cams_analyzer.cam_fire_suspect_box_extractor import CamFireSuspectBoxExtractor
from fire_smoke_classification.utils.utils import get_frame_transform


class FireAndSmokeAnomalyModelProcessor(BaseAnomalyModelProcessor):

    def __init__(self, config: DotMap):
        super().__init__(config)
        self.minimal_close_look_size = config.minimal_close_look_size

        self.frame_transform = get_frame_transform(target_size=config.target_size)
        self.model = self._get_model(backbone_name=config.backbone_name, model_kind=config.model_kind,
                                     model_weights_path=config.model_weights_path,
                                     hrcam_or_fpn_model_features_names_list=config.hrcam_or_fpn_model_features_names_list,
                                     num_classes=config.num_classes)
        self.model.to(DEVICE)
        self.model.eval()
        self.cam_fire_suspect_box_extractor = CamFireSuspectBoxExtractor(
            threshold_cam_median_multiplier=config.threshold_cam_median_multiplier)

    def run(self, input: WholeFrameBasedAnomalyModelProcessorInput) -> List[AnomalySuspectObject]:
        frame = input.model_input
        transformed_frame = self.frame_transform(Image.fromarray(cv.cvtColor(np.array(frame), cv.COLOR_RGB2BGR))).to(DEVICE)
        logits, _, map_results = self.model(transformed_frame.unsqueeze(0))
        probabilities = torch.sigmoid(logits)
        anomality = np.max(torch.sigmoid(logits).detach().cpu().numpy()) #TODO think if this is good and optimal as compared to other models
        cams = map_results.detach().cpu().numpy()[0]
        fire_suspect_box_coordinates = self.cam_fire_suspect_box_extractor.extract_close_look_box(frame, cams)

        frame_part = self._get_frame_part_corresponding_to_fire_suspect_box(frame, fire_suspect_box_coordinates)
        yolo_ann = self._get_obj_yolo_ann_from_fire_suspect_box_coordinates(frame, fire_suspect_box_coordinates,
                                                                            probabilities)
        specific_models_inputs = SpecificModelsInputs(fire_and_smoke_specific_model_processor=frame_part)
        anomaly_suspect_object = AnomalySuspectObject(yolo_ann=yolo_ann,
                                                      anomaly_model_processor_name=self.processor_name,
                                                      anomality=anomality,
                                                      specific_models_inputs=specific_models_inputs)
        return [anomaly_suspect_object]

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

    def _get_frame_part_corresponding_to_fire_suspect_box(self, frame: Image.Image,
                                                          fire_suspect_box_coordinates: Tuple[int, int, int, int])\
            -> Image:
        if fire_suspect_box_coordinates:
            y1, x1, y2, x2 = fire_suspect_box_coordinates
            if min(y2 - y1, x2 - x1) < self.minimal_close_look_size:
                return None
            frame_part = frame.crop((x1, y1, x2, y2))
        else:
            frame_part = frame
        return frame_part

    @staticmethod
    def _get_obj_yolo_ann_from_fire_suspect_box_coordinates(frame: Image,
                                                            fire_suspect_box_coordinates: Tuple[int, int, int, int],
                                                            probabilities: Union[torch.FloatTensor,
                                                                                 torch.cuda.FloatTensor]) -> ObjYoloAnn:
        frame_w, frame_h = frame.size
        if fire_suspect_box_coordinates:
            y1, x1, y2, x2 = fire_suspect_box_coordinates
        else:
            y1, x1, y2, x2 = 0, 0, frame_h, frame_w
        xc = (x1 + x2) / (2 * frame_w)
        yc = (y1 + y2) / (2 * frame_h)
        w = (x2 - x1) / frame_w
        h = (y2 - y1) / frame_h
        confidence = np.max(probabilities.detach().cpu().numpy())
        return ObjYoloAnn(class_id=-1, xc=xc, yc=yc, w=w, h=h, conf=confidence)
