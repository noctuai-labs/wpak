from data_structures.wpak_dataclasses import DangerousIncidentObject, AnomalySuspectObject, SpecificModelsInputs, ObjYoloAnn, SpecificModelProcessorInput
from anomaly_models_processors.base_anomaly_model_processor import BaseAnomalyModelProcessor
from typing import List, Union
import torch
import numpy as np
from copy import copy
from har.models_processors.har_pose_sequences_processor import HarPoseSequencesProcessor
from har.skeleton_sequence_normalizer import SkeletonSequenceNormalizer


class HarSpecificModelProcessor(BaseAnomalyModelProcessor):

    def __init__(self, config):
        self.processor_name = config.processor_name
        self.smooth_exp_weight = config.smooth_exp_weight
        self.har_pose_sequences_processor_batch_size = config.har_pose_sequences_processor_batch_size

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

    def run(self, input: SpecificModelProcessorInput) -> List[DangerousIncidentObject]:
        time_stamp = input.time_stamp
        model_inputs = input.model_inputs
        detector_output = input.filtered_detector_output
        probabilities_list = []

        trace_indices = []
        skeleton_sequences = []
        for har_specific_model_input in model_inputs:
            trace_indices.append(har_specific_model_input.trace_index)
            skeleton_sequences.append(har_specific_model_input.single_skeleton_sequence)
        if len(skeleton_sequences) > 0:
            skeletons_sequence = np.concatenate(skeleton_sequences, axis=1)
            detected_skeletons_number = np.shape(skeletons_sequence)[1]
        else:
            detected_skeletons_number = 0
        for batch_num in range(0, detected_skeletons_number, self.har_pose_sequences_processor_batch_size):
            batch_probabilities = self._get_har_probabilities(
                skeletons_sequence[:, batch_num: batch_num + self.har_pose_sequences_processor_batch_size, ...])
            probabilities_list.extend(batch_probabilities)

        self._update_results(probabilities_list, trace_indices, frame_num=time_stamp.frame_number)
        self._clean_result(frame_num=time_stamp.frame_number)

        dangerous_event_objects = []
        for sequence_num, trace_index in enumerate(trace_indices):
            dangerous_event_object = DangerousIncidentObject(yolo_ann=detector_output[sequence_num],
                                                             specific_model_processor_name=self.processor_name,
                                                             probabilities=self.result[trace_index]['probabilities'])
            dangerous_event_objects.append(dangerous_event_object)

        return dangerous_event_objects

    def _get_har_probabilities(self, skeleton_sequence: np.ndarray) -> List[np.ndarray]:
        output, feature = self.har_pose_sequences_processor.process_sequence(skeleton_sequence)
        output, feature = output[0], feature[0]
        per_person_current_probabilities = [self._get_probabilities(output[m]) for m in range(output.size(0))]
        return per_person_current_probabilities

    def _update_results(self, current_probabilities: List[np.ndarray], trace_indices: List[int], frame_num: int):
        for sequence_num, probabilities in enumerate(current_probabilities):
            trace_index = trace_indices[sequence_num]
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

    @staticmethod
    def _get_probabilities(person_output: Union[torch.FloatTensor, torch.cuda.FloatTensor]) -> np.ndarray:

        def softmax(x):
            e_x = np.exp(x - np.max(x))
            return e_x / e_x.sum()

        result = person_output.detach().cpu().numpy()
        return softmax(result)

    def _clean_result(self, frame_num: int):
        trace_indices = copy(list(self.result.keys()))
        for trace_index in trace_indices:
            if frame_num - self.result[trace_index]['last_frame_num'] > 5:
                del self.result[trace_index]
