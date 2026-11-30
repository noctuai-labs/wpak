import cv2

from root import DEVICE
from data_structures.wpak_dataclasses import (AnomalySuspectObject, DetectorBasedAnomalyModelProcessorInput,
                                              SpecificModelsInputs, ObjYoloAnn, HarSpecificModelInput)
from har.mosaic_creator import MosaicCreator
from anomaly_models_processors.base_anomaly_model_processor import BaseAnomalyModelProcessor
from typing import List, Tuple, Union
from PIL.Image import Image
import torch
import numpy as np
import copy
from dotmap import DotMap
from har.models_processors.trtpose_image_processor import TrtposeImageProcessor
from har.multi_pose_tracker import MultiPoseTracker
from har.models_processors.har_pose_sequences_processor import HarPoseSequencesProcessor
from har.skeleton_sequence_normalizer import SkeletonSequenceNormalizer


class HarAnomalyModelProcessor(BaseAnomalyModelProcessor):

    def __init__(self, config: DotMap):
        self.processor_name = config.processor_name
        self.smooth_exp_weight = config.smooth_exp_weight
        self.uncertainty_initial_frames_percentage = config.uncertainty_initial_frames_percentage

        self.model_sequence_length = config.model_sequence_length
        self.anomalous_actions_numbers = config.anomalous_actions_numbers
        self.initial_decreasing_anomality_multiplier = config.initial_decreasing_anomality_multiplier

        self.mosaic_creator = MosaicCreator(mosaic_square_size=config.mosaic_creator.mosaic_square_size,
                                            mosaic_width_in_squares=config.mosaic_creator.mosaic_width_in_squares,
                                            mosaic_height_in_squares=config.mosaic_creator.mosaic_height_in_squares,
                                            )

        self.pose_estimator_image_processor = TrtposeImageProcessor(weights_path=config.pose_estimator_image_processor.weights_path,
                                                                    min_person_overall_confidence=config.pose_estimator_image_processor.min_person_overall_confidence,
                                                                    )

        self.pose_tracker = MultiPoseTracker(model_sequence_length=config.pose_tracker.model_sequence_length,
                                             num_joints=config.pose_tracker.num_joints,
                                             max_not_detected_period=config.pose_tracker.max_not_detected_period,
                                             interpolate_empty_joints=config.pose_tracker.interpolate_empty_joints,
                                             max_frame_dis_in_pose_sizes=config.pose_tracker.max_frame_dis_in_pose_sizes
                                             )
        skeleton_sequence_normalizer = SkeletonSequenceNormalizer()
        self.har_pose_sequences_processor = HarPoseSequencesProcessor(sequence_normalizer=skeleton_sequence_normalizer,
                                                                      model_type=config.sequence_model.model_type,
                                                                      har_sequence_model_path=config.sequence_model.weights_path,
                                                                      in_channels=config.sequence_model.in_channels,
                                                                      num_classes=len(config.sequence_model.classes_labels),
                                                                      graph_args=config.sequence_model.graph_args,
                                                                      edge_importance_weighting=config.sequence_model.edge_importance_weighting
                                                                      )
        self.result = {}

    def run(self, input: DetectorBasedAnomalyModelProcessorInput) -> List[AnomalySuspectObject]:
        objects_images = input.model_inputs
        time_stamp = input.time_stamp
        filtered_detector_output = input.filtered_detector_output

        multi_pose, corresponding_detector_output_part =\
            self._get_multi_pose_and_corresponding_detector_output(objects_images, filtered_detector_output)

        self.pose_tracker.update(multi_pose, frame_num=time_stamp.frame_number)
        skeleton_sequence = self.pose_tracker.get_skeleton_sequence()
        detected_skeletons_number = np.shape(skeleton_sequence)[1]

        if detected_skeletons_number > 0:
            per_person_current_probabilities = self._get_har_probabilities(copy.deepcopy(skeleton_sequence))
            self._update_results(per_person_current_probabilities, frame_num=time_stamp.frame_number)
            self._clean_result(frame_num=time_stamp.frame_number)

        anomaly_suspect_objects = []
        for sequence_num in range(detected_skeletons_number):
            single_skeleton_sequence = np.expand_dims(skeleton_sequence[:, sequence_num, ...], 1)
            trace_index = self.pose_tracker.latest_frame_indices[sequence_num]
            anomality = self.result[trace_index]['anomaly_score']
            corresponding_obj_yolo_ann = corresponding_detector_output_part[sequence_num]
            har_specific_model_input = HarSpecificModelInput(trace_index=trace_index,
                                                             single_skeleton_sequence=single_skeleton_sequence)
            anomaly_suspect_object = AnomalySuspectObject(yolo_ann=corresponding_obj_yolo_ann,
                                                          anomaly_model_processor_name=self.processor_name,
                                                          anomality=anomality,
                                                          specific_models_inputs=SpecificModelsInputs(har_specific_model_processor=har_specific_model_input))
            anomaly_suspect_objects.append(anomaly_suspect_object)
        return anomaly_suspect_objects

    def _get_multi_pose_and_corresponding_detector_output(self, objects_images: List[Image],
                                                          detector_output: List[ObjYoloAnn]) -> Tuple[List[np.ndarray],
                                                                                                      List[ObjYoloAnn]]:
        """
        returns:
        - list of poses found in the provided objects images (the order is different and in some of the objects_images
        the pose can be not found) with coordinates corresponding to original image normalized to [0, 1]x[0, 1]
        - correspondind list of obj_yolo_ann (same order as that of poses list)
        """
        multi_pose = list()
        corresponding_detector_output_part = list()
        are_people_found_in_the_image = len(detector_output) > 0
        if are_people_found_in_the_image:
            for mosaic_num in range(0, len(detector_output), 4):
                mosaic = self.mosaic_creator.create_mosaic(objects_images[mosaic_num: mosaic_num + 4],
                                                           detector_output[mosaic_num: mosaic_num + 4])
                mosaic_multi_pose = self.pose_estimator_image_processor.extract_skeletons(mosaic)
                part_of_multi_pose, corresponding_boxes_nums = self.mosaic_creator.get_original_image_multi_pose(mosaic_multi_pose)
                for pose_num, pose in enumerate(part_of_multi_pose):
                    multi_pose.append(pose)
                    corresponding_detector_output_part.append(detector_output[mosaic_num +
                                                                              corresponding_boxes_nums[pose_num]])
        return multi_pose, corresponding_detector_output_part

    def _get_har_probabilities(self, skeleton_sequence: np.ndarray) -> List[np.ndarray]:
        output, _ = self.har_pose_sequences_processor.process_sequence(skeleton_sequence)
        output = output[0]
        per_person_current_probabilities = [self._get_probabilities(output[m]) for m in range(output.size(0))]
        return per_person_current_probabilities

    def _update_results(self, current_probabilities: List[np.ndarray], frame_num: int):
        for sequence_num, probabilities in enumerate(current_probabilities):
            trace_index = self.pose_tracker.latest_frame_indices[sequence_num]
            if trace_index in self.result:
                time_since_last_frame = frame_num - self.result[trace_index]['last_frame_num']
                history_multiplier = (1 - self.smooth_exp_weight) ** time_since_last_frame
                current_result_multiplier = 1 - history_multiplier
                self.result[trace_index]['probabilities'] = current_result_multiplier * current_probabilities[sequence_num] \
                                                    + history_multiplier * self.result[trace_index]['probabilities']
                self.result[trace_index]['last_frame_num'] = frame_num
            else:
                self.result[trace_index] = {}
                self.result[trace_index]['probabilities'] = current_probabilities[sequence_num]
                self.result[trace_index]['last_frame_num'] = frame_num
                self.result[trace_index]['first_frame_num'] = frame_num
            self.result[trace_index]['anomaly_score'] = self._get_anomaly_score(self.result[trace_index]['probabilities'])
            if frame_num - self.result[trace_index]['first_frame_num'] > self.uncertainty_initial_frames_percentage * self.model_sequence_length:
                self.result[trace_index]['anomaly_score'] =\
                    self._get_anomaly_score(self.result[trace_index]['probabilities'])
            else:
                self.result[trace_index]['anomaly_score'] =\
                    self._get_anomaly_score(self.result[trace_index]['probabilities']) * self.initial_decreasing_anomality_multiplier

    @staticmethod
    def _get_probabilities(person_output: Union[torch.FloatTensor, torch.cuda.FloatTensor]) -> np.ndarray:

        def softmax(x):
            e_x = np.exp(x - np.max(x))
            return e_x / e_x.sum()

        result = person_output.detach().cpu().numpy()
        return softmax(result)

    def _clean_result(self, frame_num: int):
        trace_indices = copy.copy(list(self.result.keys()))
        for trace_index in trace_indices:
            if frame_num - self.result[trace_index]['last_frame_num'] > 5:
                del self.result[trace_index]

    def _get_anomaly_score(self, probabilities: np.ndarray) -> float:
        anomaly_score = 0.5
        for num, probability in enumerate(probabilities):
            if num in self.anomalous_actions_numbers:
                anomaly_score += probability / 2.
            else:
                anomaly_score -= probability / 2.
        return anomaly_score
