import numpy as np
import copy
from typing import List


class MultiPoseTracker():
    """ A simple tracker for recording person poses and generating skeleton sequences.
    For actual occasion, I recommend you to implement a robuster tracker.
    Pull-requests are welcomed.
    """

    def __init__(self, model_sequence_length: int, num_joints: int, max_not_detected_period: int,
                 interpolate_empty_joints: bool, max_frame_dis_in_pose_sizes: float):

        self.model_sequence_length = model_sequence_length
        self.num_joints = num_joints
        self.max_not_detected_period = max_not_detected_period
        self.interpolate_empty_joints = interpolate_empty_joints
        self.max_frame_dis_in_pose_sizes = max_frame_dis_in_pose_sizes

        self.interpolation_weights = np.array([[1, 2, 0, 2, 1] for i in range(num_joints)]).transpose()
        self.latest_frame = 0
        self.trace_info = dict()
        self.first_free_index = 0
        self.latest_frame_indices = {}

    def update(self, multi_pose: List, frame_num: int):
        self._delete_old_traces(frame_num)
        self.latest_frame_indices = {}
        distance_matrix, closeness_matrix = self._get_distance_and_binary_closeness_matrix(multi_pose)
        processed_multi_pose_nums = []
        processed_trace_nums = []
        num_poses, num_traces = np.unravel_index(np.argsort(distance_matrix, axis=None), distance_matrix.shape)
        for num, num_pose in enumerate(num_poses):
            num_trace = num_traces[num]
            if num_pose in processed_multi_pose_nums or num_trace in processed_trace_nums:
                continue
            processed_multi_pose_nums.append(num_pose)
            processed_trace_nums.append(num_trace)
            current_pose = multi_pose[num_pose]
            if closeness_matrix[num_pose, num_trace]:
                matching_trace_index = sorted(self.trace_info.keys())[num_trace]
                self._update_matching_trace(matching_trace_index, current_pose, frame_num)
                self.latest_frame_indices[num_pose] = matching_trace_index
            else:
                self.latest_frame_indices[num_pose] = self.first_free_index
                self._add_new_trace(current_pose, frame_num)
        for num in range(len(multi_pose)):
            if num not in processed_multi_pose_nums:
                self.latest_frame_indices[num] = self.first_free_index
                self._add_new_trace(multi_pose[num], frame_num)
        self.latest_frame = frame_num

    def get_skeleton_sequence(self) -> np.ndarray:
        """
        returns train_data_sample of dim (model_sequence_length, num_person_detected_in_last_frame, 18, 3))
        if the trace for given pose is shorter than frame_num, the train_data_batch[:frame_num-min(history, frame_num),...]
        is padded with zeros
        """
        self._clean_tracker_if_empty()
        skeleton_sequences = self._initialize_skeleton_sequences_array(length=len(self.latest_frame_indices))
        for num, latest_frame_trace_index in self.latest_frame_indices.items():
            trace, latest_frame = self.trace_info[latest_frame_trace_index]
            d = trace[-self.model_sequence_length:]
            beg = self.model_sequence_length - len(d)
            skeleton_sequences[beg:, num, :, :] = d
        return skeleton_sequences

    def reset_tracker(self):
        self.trace_info = dict()
        self.latest_frame = 0
        self.first_free_index = 0

    def _get_distance_and_binary_closeness_matrix(self, multi_pose: np.ndarray):
        distance_matrix = np.zeros((len(multi_pose), len(self.trace_info.keys())))
        closeness_matrix = np.zeros((len(multi_pose), len(self.trace_info.keys())))
        for current_pose_num, current_pose in enumerate(multi_pose):
            for trace_index_num, trace_index in enumerate(sorted(self.trace_info.keys())):
                trace, latest_frame_num = self.trace_info[trace_index]
                distance, is_close = self._get_dis(trace, current_pose)
                distance_matrix[current_pose_num, trace_index_num] = distance
                closeness_matrix[current_pose_num, trace_index_num] = is_close
        return distance_matrix, closeness_matrix

    def _clean_tracker_if_empty(self):
        if len(self.trace_info) == 0:
            self.reset_tracker()

    def _initialize_skeleton_sequences_array(self, length: int) -> np.ndarray:
        return np.zeros((self.model_sequence_length, length, self.num_joints, 3))

    def _delete_old_traces(self, current_frame: int):
        trace_items = copy.copy(list(self.trace_info.keys()))
        for trace_index in trace_items:
            trace, latest_frame = self.trace_info[trace_index]
            if current_frame - latest_frame > self.max_not_detected_period:
                del self.trace_info[trace_index]

    def _update_matching_trace(self, matching_trace_index: int, current_pose: np.ndarray, current_frame_num: int):
        trace, latest_frame_num = self.trace_info[matching_trace_index]
        pad = current_frame_num - latest_frame_num - 1
        new_trace = self._cat_pose(trace, current_pose, pad)
        self.trace_info[matching_trace_index] = (new_trace, current_frame_num)

    def _add_new_trace(self, current_pose: np.ndarray, current_frame: int):
        new_trace = np.array([current_pose])
        self.trace_info[self.first_free_index] = (new_trace, current_frame)
        self.first_free_index += 1

    def _cat_pose(self, trace: np.ndarray, pose: np.ndarray, pad: int) -> np.ndarray:
        num_joint = pose.shape[0]
        if pad != 0:
            trace = np.concatenate((trace, np.zeros((pad, num_joint, 3))), 0)
        new_trace = np.concatenate((trace, [pose]), 0)
        if self.interpolate_empty_joints:
            new_trace = self._interpolate_empty_joints(new_trace)
        return new_trace

    def _interpolate_empty_joints(self, trace: np.ndarray) -> np.ndarray:
        if len(trace) >= 5:
            trace[-3, :, 0][trace[-3, :, 2] == 0] = (
                    np.sum(
                        trace[-5:, :, 2] * trace[-5:, :, 0] * self.interpolation_weights,
                        axis=0,
                    )
                    / (
                            np.sum(trace[-5:, :, 2] * self.interpolation_weights, axis=0)
                            + 0.0001
                    )
            )[trace[-3, :, 2] == 0]
            trace[-3, :, 1][trace[-3, :, 2] == 0] = (
                    np.sum(
                        trace[-5:, :, 2] * trace[-5:, :, 1] * self.interpolation_weights,
                        axis=0,
                    )
                    / (
                            np.sum(trace[-5:, :, 2] * self.interpolation_weights, axis=0)
                            + 0.0001
                    )
            )[trace[-3, :, 2] == 0]
        return trace

    def _get_dis(self, trace: np.ndarray, pose: np.ndarray) -> (float, bool):
        """
        - calculates the average distance between joints present in both pose and last pose of trace
        - estimates the average sizes of poses as ((last_wh[0] * last_wh[1]) ** 0.5 + (curr_wh[0] * curr_wh[1]) ** 0.5)
        - return mean_dis and is_close which says if mean_dis is smaller than the given fraction of pose sizes
        """
        last_pose_xy = trace[-1, :, 0:2]
        curr_pose_xy = pose[:, 0:2]
        both_joints_present_mask = np.expand_dims(np.logical_and((trace[-1, :, 2] > 0), pose[:, 2] > 0), 1)
        num_both_joints_present = np.sum(both_joints_present_mask)

        mean_dis = (((((last_pose_xy - curr_pose_xy) * both_joints_present_mask) ** 2).sum(1)) ** 0.5).sum() / num_both_joints_present
        last_wh = (last_pose_xy[:, 0][last_pose_xy[:, 0] != 0].max() - last_pose_xy[:, 0][last_pose_xy[:, 0] != 0].min(),
                   last_pose_xy[:, 1][last_pose_xy[:, 1] != 0].max() - last_pose_xy[:, 1][last_pose_xy[:, 1] != 0].min())
        curr_wh = (curr_pose_xy[:, 0][curr_pose_xy[:, 0] != 0].max() - curr_pose_xy[:, 0][curr_pose_xy[:, 0] != 0].min(),
                   curr_pose_xy[:, 1][curr_pose_xy[:, 1] != 0].max() - curr_pose_xy[:, 1][curr_pose_xy[:, 1] != 0].min())
        scale = ((last_wh[0] * last_wh[1]) ** 0.5 + (curr_wh[0] * curr_wh[1]) ** 0.5) + 0.0001
        is_close = mean_dis < scale * self.max_frame_dis_in_pose_sizes
        return mean_dis, is_close
