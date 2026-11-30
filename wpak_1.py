import copy

from data_structures.wpak_dataclasses import WPAK1RunResults, DetectorBasedAnomalyModelProcessorInput, ObjYoloAnn,\
    WholeFrameBasedAnomalyModelProcessorInput, AnomalyModelInput, AnomalySuspectObject
from frame_provider import FrameProvider
from anomaly_models_processors.base_anomaly_model_processor import BaseAnomalyModelProcessor
from detector_processors.base_detector_processor import BaseDetectorProcessor
from typing import List, Dict, Type, TypeVar
import sys

DetectorProcessor = TypeVar('DetectorProcessor', bound=BaseDetectorProcessor)
DetectorBasedAnomalyModelProcessor = TypeVar('DetectorBasedAnomalyModelProcessor', bound=BaseAnomalyModelProcessor)
WholeFrameAnomalyModelProcessor = TypeVar('WholeFrameAnomalyModelProcessor', bound=BaseAnomalyModelProcessor)


class WPAK_1:

    def __init__(self, detector_processor: DetectorProcessor,
                 detector_based_anomaly_models_processors: Dict[str, DetectorBasedAnomalyModelProcessor],
                 whole_frame_based_anomaly_models_processors: Dict[str, WholeFrameAnomalyModelProcessor],
                 yolo_ann_class_ids: Dict[str, int],
                 modify_confidences_with_previous_detections: bool):

        self.detector_processor = detector_processor
        self.detector_based_anomaly_models_processors = detector_based_anomaly_models_processors
        self.whole_frame_based_anomaly_models_processors = whole_frame_based_anomaly_models_processors

        self.yolo_ann_class_ids = yolo_ann_class_ids
        self.previous_detector_output = None
        self.modify_confidences_with_previous_detections = modify_confidences_with_previous_detections

    def run(self, frame_provider: FrameProvider) -> WPAK1RunResults:

        captured_frame = frame_provider.history[-1]
        if len(self.detector_based_anomaly_models_processors) > 0:
            if self.detector_processor:
                detector_output = self.detector_processor.run(captured_frame.image, self.previous_detector_output,
                                                              self.modify_confidences_with_previous_detections)
                self.previous_detector_output = detector_output
            else:
                sys.exit('detector is not defined, but some anomaly models need it')

        anomaly_suspect_objects = []
        for model_processor_name, anomaly_model_processor in self.detector_based_anomaly_models_processors.items():
            detector_based_anomaly_model_processor_input = self._get_detector_based_anomaly_model_processor_input(
                detector_output,
                model_processor_name,
                frame_provider)
            anomaly_suspect_objects.extend(anomaly_model_processor.run(detector_based_anomaly_model_processor_input))
        for model_processor_name, anomaly_model_processor in self.whole_frame_based_anomaly_models_processors.items():
            whole_frame_based_anomaly_model_processor_input = self._get_whole_frame_based_anomaly_model_processor_input(
                model_processor_name,
                frame_provider)
            anomaly_suspect_objects.extend(anomaly_model_processor.run(whole_frame_based_anomaly_model_processor_input))
        anomaly_suspect_objects = self._integrate_anomaly_suspect_objects(anomaly_suspect_objects)
        wpak_1_run_results = WPAK1RunResults(anomaly_suspect_objects=anomaly_suspect_objects,
                                             time_stamp=captured_frame.time_stamp)
        return wpak_1_run_results

    def _get_detector_based_anomaly_model_processor_input(self, detector_output: List[ObjYoloAnn],
                                                          model_processor_name: str,
                                                          frame_provider: FrameProvider)\
            -> DetectorBasedAnomalyModelProcessorInput:
        time_stamp = frame_provider.history[-1].time_stamp
        filtered_detector_output = self._filter_detector_output(detector_output, model_processor_name)
        model_inputs = []
        for obj_yolo_ann in filtered_detector_output:
            model_inputs.append(self._get_anomaly_model_input(obj_yolo_ann, frame_provider, model_processor_name))
        anomaly_model_processor_input = DetectorBasedAnomalyModelProcessorInput(time_stamp=time_stamp,
                                                                                model_inputs=model_inputs,
                                                                                filtered_detector_output=filtered_detector_output)
        return anomaly_model_processor_input

    @staticmethod
    def _get_whole_frame_based_anomaly_model_processor_input(model_processor_name: str, frame_provider: FrameProvider)\
            -> WholeFrameBasedAnomalyModelProcessorInput:
        if model_processor_name == 'fire_and_smoke_anomaly_model_processor':
            captured_frame = frame_provider.history[-1]
            whole_frame_based_anomaly_model_processor_input = WholeFrameBasedAnomalyModelProcessorInput(
                model_input=captured_frame.image, time_stamp=captured_frame.time_stamp)
        else:
            sys.exit(f'no get_whole_frame_based_anomaly_model_processor_input function part for the name of'
                     f'whole_frame_based_anomaly_model {model_processor_name}')
        return whole_frame_based_anomaly_model_processor_input  #TODO modify this function if needed

    def _filter_detector_output(self, detector_output: List[ObjYoloAnn], model_processor_name: str) -> List[ObjYoloAnn]:
        filtered_detector_output = []
        for obj_yolo_ann in detector_output:
            if (obj_yolo_ann.class_id == self.yolo_ann_class_ids['human'] and
                    model_processor_name in ['har_anomaly_model_processor',
                                             'detector_object_appearance_anomaly_model_processor',
                                             'appearance_embedding_clustering_processor',]):
                filtered_detector_output.append(obj_yolo_ann)
            elif (obj_yolo_ann.class_id != self.yolo_ann_class_ids['human'] and
                  model_processor_name in ['detector_object_appearance_anomaly_model_processor',
                                           'non_human_motion_anomaly_model_processor',
                                           'appearance_embedding_clustering_processor',]):
                filtered_detector_output.append(obj_yolo_ann)

        return filtered_detector_output  #TODO modify this filter function if needed

    def _get_anomaly_model_input(self, obj_yolo_ann: ObjYoloAnn, frame_provider: FrameProvider,
                                 model_processor_name: str) -> AnomalyModelInput:
        if model_processor_name in ['har_anomaly_model_processor']:
            anomaly_model_input =\
                frame_provider.get_image_fragment(obj_yolo_ann=self._enlarge_bounding_box_if_possible(obj_yolo_ann),
                                                  index=-1)
        elif model_processor_name in ['detector_object_appearance_anomaly_model_processor',
                                      'appearance_embedding_clustering_processor']:
            anomaly_model_input = frame_provider.get_image_fragment(obj_yolo_ann=obj_yolo_ann, index=-1)
        elif model_processor_name in ['non_human_motion_anomaly_model_processor']:
            anomaly_model_input = frame_provider.get_images_fragments(obj_yolo_ann=obj_yolo_ann,
                                                                      indices=[-4, -3, -2, -1])
        else:
            sys.exit(f'no _get_anomaly_model_input function part for the name of'
                     f'detector_based_anomaly_model {model_processor_name}')

        return anomaly_model_input     #TODO modify this function if needed

    def _integrate_anomaly_suspect_objects(self, anomaly_suspect_objects: List[AnomalySuspectObject])\
            -> List[AnomalySuspectObject]:  #TODO maybe in the future it will be resonable to implement this function, for now it is fine to do nothing here
        return anomaly_suspect_objects

    @staticmethod
    def _enlarge_bounding_box_if_possible(obj_yolo_ann: ObjYoloAnn) -> ObjYoloAnn:
        obj_yolo_ann_with_enlarged_box = copy.deepcopy(obj_yolo_ann)
        x1 = max(0., obj_yolo_ann.xc - 0.6 * obj_yolo_ann.w)
        y1 = max(0., obj_yolo_ann.yc - 0.6 * obj_yolo_ann.h)
        x2 = min(1., obj_yolo_ann.xc + 0.6 * obj_yolo_ann.w)
        y2 = min(1., obj_yolo_ann.yc + 0.6 * obj_yolo_ann.h)
        obj_yolo_ann_with_enlarged_box.xc = (x1 + x2) / 2
        obj_yolo_ann_with_enlarged_box.yc = (y1 + y2) / 2
        obj_yolo_ann_with_enlarged_box.w = (x2 - x1)
        obj_yolo_ann_with_enlarged_box.h = (y2 - y1)
        return obj_yolo_ann_with_enlarged_box
