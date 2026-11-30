import numpy as np
import torch
from model.processor import BaseProcessor

from yolov5.utils.general import non_max_suppression, scale_coords, xywh2xyxy, box_iou


class YoloPostprocessor(BaseProcessor):
    def __init__(self, input_image_shape, conf_thres=0.25, iou_thres=0.5, classes=[0], agnostic_nms=False):
        assert len(input_image_shape) == 2    # input frame size (to the har_model) (H, W)

        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.classes = classes
        self.agnostic_nms = agnostic_nms
        self.input_image_shape = input_image_shape


    def __call__(self, model_output, original_image_shape, previous_detections=None,
                 modify_confidences_with_previous_detections=False):
        if previous_detections and modify_confidences_with_previous_detections:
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

    def _modify_confidences(self, model_output, previous_detections, original_image_shape):
        iou_thr = 0.73   #TODO IMPORTANT: to avoid multiple detections with nms it should be imposed: (2* iou_thr - 1) > nms_iou_thres; it should be considered to impose it automatically
        time_weight = 0.05  #TODO moving average should be adjusted to fps, pose verification and particular application
        if len(previous_detections) > 0 and len(model_output) > 0:
            previous_detections = torch.unsqueeze(torch.cat(previous_detections), dim=0)
            previous_boxes = previous_detections[:, :4]
            previous_confidences = previous_detections[:, 4]
            confidences = model_output[:, :, 4] * model_output[:, :, 5]
            boxes = scale_coords(self.input_image_shape, xywh2xyxy(model_output[0, :, :4]), original_image_shape).round()
            iou_table = box_iou(boxes, previous_boxes)     # (Tensor[N, M]): N-num of current_boxes, M-num of previous boxes
            new_confidences_candidates = [(time_weight * confidences + (1. - time_weight) * previous_confidences[j]
                                          * (iou_table[:, j] > iou_thr)) for j in range(len(previous_confidences))]
            new_confidences_candidates.append(confidences)
            new_confidences = torch.max(torch.cat(new_confidences_candidates), dim=0).values
            sqrt_confidences = torch.sqrt(new_confidences)
            model_output[:, :, 4] = sqrt_confidences
            model_output[:, :, 5] = sqrt_confidences
        return model_output
