import numpy as np
import torch
from root import DEVICE
from typing import List, Union, Tuple
from yolov5_v6_1_nms_labeling.models.experimental import attempt_load
from yolov5_v6_1_nms_labeling.utils.augmentations import letterbox
from yolov5_v6_1_nms_labeling.utils.general import non_max_suppression, scale_coords, xywh2xyxy
from yolov5_v6_1_nms_labeling.utils.metrics import box_iou
from data_structures.wpak_dataclasses import ObjYoloAnn
from PIL.Image import Image
from dotmap import DotMap
from detector_processors.base_detector_processor import BaseDetectorProcessor


class Yolov5DetectorProcessor(BaseDetectorProcessor):

    def __init__(self, config: DotMap):
        super().__init__(config)
        self.model = self._get_model(config.weights_path)
        self.model.eval()
        self.input_width = config.input_width
        self.input_height = config.input_height
        self.input_image_shape = (config.input_height, config.input_width)

        self.conf_thres = config.conf_thres
        self.iou_thres = config.iou_thres
        self.classes = config.classes
        self.agnostic_nms = config.agnostic_nms

    def run(self, image: Image, previous_detector_output: List[ObjYoloAnn],
            modify_confidences_with_previous_detections: bool) -> List[ObjYoloAnn]:
        """
        previous_detections - output of detector_postprocessor from previous frame
        modify_confidences_with_previous_detections - boolean; weather or not modify confidences based on previous detections
        """
        image = np.array(image)
        original_image_shape = np.shape(image)
        previous_detections = self._create_model_ouput_from_list_of_obj_yolo_anns(previous_detector_output,
                                                                                  original_image_shape)
        img = self._preprocess_input(image.copy())
        model_output = self.model(img, augment=False)[0]
        output = self._postprocess_model_output(model_output, original_image_shape, previous_detections,
                                                modify_confidences_with_previous_detections)
        detector_output = self._create_list_of_obj_yolo_anns_from_output(output, original_image_shape)
        return detector_output

    def _get_model(self, weights_path: str) -> torch.nn.Module:
        model = attempt_load(weights_path, map_location=DEVICE)
        return model

    def _preprocess_input(self, image: Image) -> Union[torch.FloatTensor, torch.cuda.FloatTensor]:
        img = letterbox(image, new_shape=self.input_width)[0]

        # Convert
        img = img.transpose(2, 0, 1)
        img = np.ascontiguousarray(img)

        img = torch.from_numpy(img).to(DEVICE)
        img = img.float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)
        return img

    def _postprocess_model_output(self, model_output: Union[torch.FloatTensor, torch.cuda.FloatTensor],
                                  original_image_shape: Tuple[int, int, int],
                                  previous_detections: torch.FloatTensor = None,
                                  modify_confidences_with_previous_detections: bool = False)\
            -> List[Union[torch.FloatTensor, torch.cuda.FloatTensor]]:
        if previous_detections is not None and modify_confidences_with_previous_detections:
            model_output = self._modify_confidences(model_output, previous_detections, original_image_shape)
        pred = non_max_suppression(model_output, self.conf_thres, self.iou_thres, classes=self.classes,
                                   agnostic=self.agnostic_nms)
        new_pred = []
        for i, det in enumerate(pred):  # detections per image

            if det is not None and len(det):
                # Rescale boxes from img_size to im0 size
                det[:, :4] = scale_coords(self.input_image_shape, det[:, :4], original_image_shape).round()

                new_pred += det

        return new_pred

    def _modify_confidences(self, model_output: Union[torch.FloatTensor, torch.cuda.FloatTensor],
                            previous_detections: torch.FloatTensor, original_image_shape: Tuple[int, int, int])\
            -> Union[torch.FloatTensor, torch.cuda.FloatTensor]:
        iou_thr = 0.73  # IMPORTANT: to avoid multiple detections with nms it should be imposed: (2* iou_thr - 1) > nms_iou_thres; it should be considered to impose it automatically
        time_weight = 0.05  # TODO moving average should be / can be adjusted to fps and particular application
        if len(previous_detections) > 0 and len(model_output) > 0:
            previous_boxes = previous_detections[:, :4]
            previous_classes = previous_detections[:, 5]
            previous_confidences = previous_detections[:, 4]
            max_class_model_output_confidences, max_class_model_output_indices = torch.max(model_output[:, :, 5:], 2)
            confidences = model_output[:, :, 4] * max_class_model_output_confidences
            boxes = scale_coords(self.input_image_shape, xywh2xyxy(model_output[0, :, :4]), original_image_shape).round()
            iou_table = box_iou(boxes,
                                previous_boxes.to(DEVICE))  # (Tensor[N, M]): N-num of current_boxes, M-num of previous boxes
            new_confidences_candidates = [(time_weight * confidences + (1. - time_weight) * previous_confidences[j]
                                           * (iou_table[:, j] > iou_thr)
                                           * (max_class_model_output_indices == int(previous_classes[j])))
                                          for j in range(len(previous_confidences))]
            new_confidences_candidates.append(confidences)
            new_confidences = torch.max(torch.cat(new_confidences_candidates), dim=0).values
            sqrt_confidences = torch.sqrt(new_confidences)
            model_output[:, :, 4] = sqrt_confidences
            max_class_model_output_indices += 5
            model_output[0][
                torch.arange(len(max_class_model_output_indices[0])), max_class_model_output_indices[
                    0]] = sqrt_confidences
        return model_output

    @staticmethod
    def _create_list_of_obj_yolo_anns_from_output(output: List[Union[torch.FloatTensor, torch.cuda.FloatTensor]],
                                                  original_image_shape: Tuple[int, int, int]) -> List[ObjYoloAnn]:
        list_of_obj_yolo_anns = []
        for box in output:
            x1, y1, x2, y2, conf, category_num = box.detach().cpu().numpy()
            xc = (x1 + x2) / (2 * original_image_shape[1])
            yc = (y1 + y2) / (2 * original_image_shape[0])
            w = (x2 - x1) / (original_image_shape[1])
            h = (y2 - y1) / (original_image_shape[0])
            list_of_obj_yolo_anns.append(ObjYoloAnn(class_id=category_num, xc=xc, yc=yc, w=w, h=h, conf=conf))
        return list_of_obj_yolo_anns

    @staticmethod
    def _create_model_ouput_from_list_of_obj_yolo_anns(obj_yolo_anns: List[ObjYoloAnn],
                                                       original_image_shape: Tuple[int, int, int])\
            -> Union[torch.FloatTensor, torch.cuda.FloatTensor]:
        if obj_yolo_anns:
            model_output_list = []
            for obj_yolo_ann in obj_yolo_anns:
                class_id, xc, yc, w = obj_yolo_ann.class_id, obj_yolo_ann.xc, obj_yolo_ann.yc, obj_yolo_ann.w
                h, conf = obj_yolo_ann.h, obj_yolo_ann.conf
                x1 = int((xc - w / 2) * original_image_shape[1])
                y1 = int((yc - h / 2) * original_image_shape[0])
                x2 = int((xc + w / 2) * original_image_shape[1])
                y2 = int((yc + h / 2) * original_image_shape[0])
                box = [x1, y1, x2, y2, conf, class_id]
                model_output_list.append(box)
            model_output = torch.tensor(model_output_list)
        else:
            model_output = None
        return model_output
