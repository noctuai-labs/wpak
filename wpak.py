import sys

from data_structures.wpak_dataclasses import AnomalySuspectObject, WPAK2Input, WPAK1RunResults, WPAK2RunResults
from frame_provider import FrameProvider
from wpak_1 import WPAK_1
from wpak_2 import WPAK_2
from typing import Dict


class WPAK:

    def __init__(self, wpak_1: WPAK_1, wpak_2: WPAK_2):
        self.wpak_1 = wpak_1
        self.wpak_2 = wpak_2

    def run_step_1(self, frame_provider: FrameProvider) -> WPAK1RunResults:
        wpak_1_run_results = self.wpak_1.run(frame_provider)
        return wpak_1_run_results

    def run_step_2(self, wpak_2_input: WPAK2Input) -> WPAK2RunResults:
        wpak_2_run_results = self.wpak_2.run(wpak_2_input)
        return wpak_2_run_results

    def get_anomaly_object_to_zoom_if_recommended(self, wpak_1_run_results: WPAK1RunResults) -> AnomalySuspectObject:    #TODO
        return None

    def create_wpak_2_input_after_zoom(self, anomaly_suspect_object_to_zoom: AnomalySuspectObject,
                                       frame_provider: FrameProvider) -> WPAK2Input:    #TODO add here other zoom-allowed anomaly types if needed
        if anomaly_suspect_object_to_zoom.anomaly_model_processor_name == 'fire_and_smoke_anomaly_model_processor':
            yolo_ann = anomaly_suspect_object_to_zoom.yolo_ann
            zoomed_captured_frame = frame_provider[-1]
            image_width, image_height = zoomed_captured_frame.image.size
            if yolo_ann.w / yolo_ann.h <= image_width / image_height:
                crop_w = yolo_ann.w * (image_height / yolo_ann.h)
                left = int((image_width - crop_w) / 2)
                upper = 0
                right = int((image_width + crop_w) / 2)
                lower = image_height
            else:
                crop_h = yolo_ann.h * (image_width / yolo_ann.w)
                left = 0
                upper = int((image_height - crop_h) / 2)
                right = image_width
                lower = int((image_height + crop_h) / 2)
            anomaly_suspect_object_to_zoom.specific_models_inputs.fire_and_smoke_anomaly_model_processor = \
                zoomed_captured_frame.image.crop((left, upper, right, lower))
        else:
            sys.exit('wrong anomaly_model_processor_name to zoom')
        return WPAK2Input(anomaly_suspect_objects=[anomaly_suspect_object_to_zoom],
                          time_stamp=zoomed_captured_frame.time_stamp)

    def decide_if_remain_zoomed(self, wpak_1_run_results: WPAK1RunResults, wpak_2_run_results: WPAK2RunResults) -> bool:    #TODO in the future if needed
        return False

    @staticmethod
    def filter_anomaly_suspect_objects(wpak_1_run_results: WPAK1RunResults, anomaly_thresholds: Dict[str, float])\
            -> WPAK2Input:
        filtered_anomaly_suspect_objects = []
        for anomaly_suspect_object in wpak_1_run_results.anomaly_suspect_objects:
            anomaly_model_processor_name = anomaly_suspect_object.anomaly_model_processor_name
            anomality = anomaly_suspect_object.anomality
            if anomality > anomaly_thresholds[anomaly_model_processor_name]:
                filtered_anomaly_suspect_objects.append(anomaly_suspect_object)
        wpak_1_run_results.anomaly_suspect_objects = filtered_anomaly_suspect_objects
        return wpak_1_run_results
