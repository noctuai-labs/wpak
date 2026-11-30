import copy

import cv2 as cv
import numpy as np

from data_structures.wpak_dataclasses import AnomalySuspectObject, WPAK2Input, WPAK1RunResults, WPAK2RunResults, DangerousIncidentObject, ObjYoloAnn
from typing import Dict, List, Tuple, Union
from datetime import timedelta


class MultipleCamerasResultsAggregator:

    def __init__(self, cameras_set_homography_transforms_dict: Dict[str, Dict[str, List[List[float]]]],
                 delta_t_1: timedelta, delta_t_2: timedelta, volume_weights_power: float, average_power: float,
                 correspondence_distance_threshold: float):
        """
        Exemplary cameras_set_homography_transforms_dict:
        {'camera_1': {'camera_2': {'source_convex_hull': [[0.775, 0.525], [0.775, 0.375], [0.725, 0.275], [0.675, 0.225],
        [0.575, 0.175], [0.425, 0.125], [0.275, 0.275], [0.125, 0.475], [0.125, 0.525], [0.275, 0.675], [0.425, 0.725]],
        'destination_convex_hull': [[0.475, 0.775], [0.625, 0.675], [0.725, 0.575], [0.675, 0.225], [0.525, 0.175],
        [0.425, 0.175], [0.325, 0.225], [0.225, 0.325], [0.225, 0.475], [0.325, 0.775], [0.375, 0.825]],
        'homography': [[-2720414.623408197, -14811113.601534814, 3278379.464156406], [5478520.378982812,
        -11921614.671936167, -1701655.4964767962], [1577016.0474777126, -22209218.260030422, 1.0]]}, 'camera_3':.....},
        'camera_2': .....
        }
        """
        self.cameras_set_homography_transforms_dict = cameras_set_homography_transforms_dict
        self.delta_t_1 = delta_t_1  # maximal time difference between the most recently updated results and the results that are taken into account while aggregating multiple camera results
        self.delta_t_2 = delta_t_2  # maximal time difference between the results from two streams which objects are allowed to be identified with each other
        self.volume_weights_power = volume_weights_power
        self.average_power = average_power
        self.correspondence_distance_threshold = correspondence_distance_threshold
        self.single_camera_wpak_1_results = {}
        self.aggregated_wpak_1_results = {}
        self.single_camera_wpak_2_results = {}
        self.aggregated_wpak_2_results = {}

    def get_multiple_cameras_wpak_1_results(self) -> Dict[str, WPAK1RunResults]:
        self._aggregate_the_recently_updated_wpak_1_results()
        return self.aggregated_wpak_1_results

    def get_multiple_cameras_wpak_2_results(self) -> Dict[str, WPAK2RunResults]:
        self._aggregate_the_recently_updated_wpak_2_results()
        return self.aggregated_wpak_2_results

    def update_single_camera_wpak_1_results(self, camera_name: str, camera_wpak_1_results: WPAK1RunResults):
        assert camera_name in self.cameras_set_homography_transforms_dict.keys(), f'{camera_name} is not contained in cameras_set_homography_transforms_dict'
        self.single_camera_wpak_1_results[camera_name] = camera_wpak_1_results

    def update_single_camera_wpak_2_results(self, camera_name: str, camera_wpak_2_results: WPAK2RunResults):
        assert camera_name in self.cameras_set_homography_transforms_dict.keys(), f'{camera_name} is not contained in cameras_set_homography_transforms_dict'
        self.single_camera_wpak_2_results[camera_name] = camera_wpak_2_results

    def _aggregate_the_recently_updated_wpak_1_results(self):
        camera_names = self._get_camera_names_for_the_recently_updated_wpak_1_results()
        self.aggregated_wpak_1_results = {}
        camera_names_pairs = [(camera_name_1, camera_name_2) for idx, camera_name_1 in enumerate(camera_names)
                              for camera_name_2 in camera_names[idx + 1:]]
        anomaly_suspect_objects_identification_matrix_dict = {}
        for camera_names_pair in camera_names_pairs:
            if (camera_names_pair[0] in self.cameras_set_homography_transforms_dict.keys()
                    and camera_names_pair[1] in self.cameras_set_homography_transforms_dict[camera_names_pair[0]]):
                if (abs((self.single_camera_wpak_1_results[camera_names_pair[0]].time_stamp.datetime -
                        self.single_camera_wpak_1_results[camera_names_pair[1]].time_stamp.datetime).total_seconds()) <=
                        self.delta_t_2.total_seconds()):
                    corresponding_objects_nums_pairs, correspondence_distances = self._identify_wpak_1_results_objects(camera_names_pair)
                    anomaly_suspect_objects_identification_matrix_dict = self._update_identification_matrix_dict(
                        anomaly_suspect_objects_identification_matrix_dict, camera_names_pair,
                        corresponding_objects_nums_pairs, correspondence_distances)
        anomaly_suspect_objects_identification_matrix_dict =\
            self._clean_identification_matrix_dict_based_on_objects_transitive_relation(anomaly_suspect_objects_identification_matrix_dict)
        self._aggregate_wpak_1_results_based_on_anomaly_suspect_objects_identification_matrix_dict(
            camera_names,
            anomaly_suspect_objects_identification_matrix_dict)

    def _aggregate_the_recently_updated_wpak_2_results(self):
        camera_names = self._get_camera_names_for_the_recently_updated_wpak_2_results()
        self.aggregated_wpak_2_results = {}
        camera_names_pairs = [(camera_name_1, camera_name_2) for idx, camera_name_1 in enumerate(camera_names)
                              for camera_name_2 in camera_names[idx + 1:]]
        dangerous_incident_objects_identification_matrix_dict = {}
        for camera_names_pair in camera_names_pairs:
            if (camera_names_pair[0] in self.cameras_set_homography_transforms_dict.keys()
                    and camera_names_pair[1] in self.cameras_set_homography_transforms_dict[camera_names_pair[0]]):
                if (abs((self.single_camera_wpak_2_results[camera_names_pair[0]].time_stamp.datetime -
                        self.single_camera_wpak_2_results[camera_names_pair[1]].time_stamp.datetime).total_seconds()) <=
                        self.delta_t_2.total_seconds()):
                    corresponding_objects_nums_pairs, correspondence_distances = self._identify_wpak_2_results_objects(camera_names_pair)
                    dangerous_incident_objects_identification_matrix_dict = self._update_identification_matrix_dict(
                        dangerous_incident_objects_identification_matrix_dict, camera_names_pair,
                        corresponding_objects_nums_pairs, correspondence_distances)
        dangerous_incident_objects_identification_matrix_dict =\
            self._clean_identification_matrix_dict_based_on_objects_transitive_relation(dangerous_incident_objects_identification_matrix_dict)
        self._aggregate_wpak_2_results_based_on_dangerous_incident_objects_identification_matrix_dict(
            camera_names,
            dangerous_incident_objects_identification_matrix_dict)

    def _aggregate_wpak_1_results_based_on_anomaly_suspect_objects_identification_matrix_dict(
            self, camera_names: List[str], anomaly_suspect_objects_identification_matrix_dict):
        for camera_name in camera_names:
            aggregated_camera_anomaly_suspect_objects = []
            for object_num, anomaly_suspect_object in enumerate(self.single_camera_wpak_1_results[camera_name].anomaly_suspect_objects):
                corresponding_anomaly_suspect_objects = [anomaly_suspect_object]
                if (camera_name, object_num) in anomaly_suspect_objects_identification_matrix_dict.keys():
                    for (other_camera_name, other_object_num) in anomaly_suspect_objects_identification_matrix_dict[(camera_name, object_num)].keys():
                        if self.single_camera_wpak_1_results[other_camera_name].anomaly_suspect_objects[other_object_num].anomaly_model_processor_name == anomaly_suspect_object.anomaly_model_processor_name:
                            corresponding_anomaly_suspect_objects.append(self.single_camera_wpak_1_results[other_camera_name].anomaly_suspect_objects[other_object_num])
                aggregated_camera_anomaly_suspect_objects.append(self.modify_anomaly_suspect_object_with_aggregated_information(corresponding_anomaly_suspect_objects))
            assert len(self.single_camera_wpak_1_results[camera_name].anomaly_suspect_objects) == len(aggregated_camera_anomaly_suspect_objects), 'Different number of objects after modification of anomalities'
            # print('anomalities: ',
            #       [obj.anomality for obj in self.single_camera_wpak_1_results[camera_name].anomaly_suspect_objects])
            # print('mod anomalities: ', [obj.anomality for obj in aggregated_camera_anomaly_suspect_objects])
            self.aggregated_wpak_1_results[camera_name] = WPAK1RunResults(anomaly_suspect_objects=aggregated_camera_anomaly_suspect_objects,
                                                                          time_stamp=self.single_camera_wpak_1_results[camera_name].time_stamp)

    def _aggregate_wpak_2_results_based_on_dangerous_incident_objects_identification_matrix_dict(self, camera_names,
                                                                                                 dangerous_incident_objects_identification_matrix_dict):
        for camera_name in camera_names:
            aggregated_camera_dangerous_incident_objects = []
            for object_num, dangerous_incident_object in enumerate(self.single_camera_wpak_2_results[camera_name].dangerous_incident_objects):
                corresponding_dangerous_incident_objects = [dangerous_incident_object]
                if (camera_name, object_num) in dangerous_incident_objects_identification_matrix_dict.keys():
                    for (other_camera_name, other_object_num) in dangerous_incident_objects_identification_matrix_dict[(camera_name, object_num)].keys():
                        if self.single_camera_wpak_2_results[other_camera_name].dangerous_incident_objects[other_object_num].specific_model_processor_name == dangerous_incident_object.specific_model_processor_name:
                            corresponding_dangerous_incident_objects.append(self.single_camera_wpak_2_results[other_camera_name].dangerous_incident_objects[other_object_num])
                aggregated_camera_dangerous_incident_objects.append(self.modify_dangerous_incident_object_with_aggregated_information(corresponding_dangerous_incident_objects))
            assert len(self.single_camera_wpak_2_results[camera_name].dangerous_incident_objects) == len(aggregated_camera_dangerous_incident_objects), 'Different number of objects after modification of probabilities'
            # print('anomalities: ',
            #       [obj.anomality for obj in self.single_camera_wpak_1_results[camera_name].anomaly_suspect_objects])
            # print('mod anomalities: ', [obj.anomality for obj in aggregated_camera_anomaly_suspect_objects])
            self.aggregated_wpak_2_results[camera_name] = WPAK2RunResults(dangerous_incident_objects=aggregated_camera_dangerous_incident_objects,
                                                                          time_stamp=self.single_camera_wpak_2_results[camera_name].time_stamp)

    def _get_camera_names_for_the_recently_updated_wpak_1_results(self) -> List[str]:
        date_times = [single_camera_wpak_1_results.time_stamp.datetime for camera_name, single_camera_wpak_1_results
                      in self.single_camera_wpak_1_results.items()]
        date_times.sort()
        most_recently_updated_wpak_1_result_datatime = date_times[-1]
        camera_names_for_the_recently_updated_wpak_1_results =\
            [camera_name for camera_name, single_camera_wpak_1_reuslts in self.single_camera_wpak_1_results.items()
             if (most_recently_updated_wpak_1_result_datatime - single_camera_wpak_1_reuslts.time_stamp.datetime)
             <= self.delta_t_1]
        return camera_names_for_the_recently_updated_wpak_1_results

    def _get_camera_names_for_the_recently_updated_wpak_2_results(self) -> List[str]:
        date_times = [single_camera_wpak_2_results.time_stamp.datetime for camera_name, single_camera_wpak_2_results
                      in self.single_camera_wpak_2_results.items()]
        date_times.sort()
        most_recently_updated_wpak_2_result_datatime = date_times[-1]
        camera_names_for_the_recently_updated_wpak_2_results =\
            [camera_name for camera_name, single_camera_wpak_2_results in self.single_camera_wpak_2_results.items()
             if (most_recently_updated_wpak_2_result_datatime - single_camera_wpak_2_results.time_stamp.datetime)
             <= self.delta_t_1]
        return camera_names_for_the_recently_updated_wpak_2_results

    def _get_cameras_corresponding_wpak_1_results_numbers_pairs_dict(self, camera_names_pairs: List[Tuple[str, str]])\
            -> Dict[Tuple[str, str], List[Tuple[int, int]]]:
        pass

    @staticmethod
    def _update_identification_matrix_dict(objects_identification_matrix_dict: Dict[Tuple[str, int], Dict[Tuple[str, int], float]],
                                           camera_names_pair: Tuple[str, str],
                                           corresponding_objects_nums_pairs: List[List[int]],
                                           correspondence_distances):
        camera_name_1, camera_name_2 = camera_names_pair
        for pair_num, objects_nums_pair in enumerate(corresponding_objects_nums_pairs):
            if not (camera_name_1, objects_nums_pair[0]) in objects_identification_matrix_dict:
                objects_identification_matrix_dict[(camera_name_1, objects_nums_pair[0])] = {}
            if not (camera_name_2, objects_nums_pair[1]) in objects_identification_matrix_dict:
                objects_identification_matrix_dict[(camera_name_2, objects_nums_pair[1])] = {}
            objects_identification_matrix_dict[(camera_name_1,
                                                objects_nums_pair[0])][(camera_name_2,
                                                                                        objects_nums_pair[1])]\
                = correspondence_distances[pair_num]
            objects_identification_matrix_dict[(camera_name_2,
                                                objects_nums_pair[1])][(camera_name_1,
                                                                                        objects_nums_pair[0])] \
                = correspondence_distances[pair_num]
        return objects_identification_matrix_dict

    def modify_anomaly_suspect_object_with_aggregated_information(self,
                                                                  anomaly_suspect_objects: List[AnomalySuspectObject])\
            -> AnomalySuspectObject:
        anomalities = [anomaly_suspect_object.anomality for anomaly_suspect_object in anomaly_suspect_objects]
        volumes = [self._get_box_area(anomaly_suspect_object.yolo_ann) for anomaly_suspect_object in anomaly_suspect_objects]
        weights = np.power(np.array(volumes), self.volume_weights_power)
        new_anomality = np.power(np.sum(weights * np.power(anomalities, self.average_power)) / np.sum(weights),
                                 1 / self.average_power)
        modified_anomaly_suspect_object = copy.deepcopy(anomaly_suspect_objects[0])
        modified_anomaly_suspect_object.anomality = new_anomality
        return modified_anomaly_suspect_object

    def modify_dangerous_incident_object_with_aggregated_information(
            self, dangerous_incident_objects: List[DangerousIncidentObject]) -> DangerousIncidentObject:
        probabilities = [dangerous_incident_object.probabilities for dangerous_incident_object in dangerous_incident_objects]
        volumes = [self._get_box_area(dangerous_incident_object.yolo_ann) for dangerous_incident_object in dangerous_incident_objects]
        weights = np.power(np.array(volumes), self.volume_weights_power)
        new_probabilities = np.power(np.einsum('ij,i->j', np.power(probabilities, self.average_power), weights) / np.sum(weights),
                                 1 / self.average_power)
        modified_dangerous_incident_object = copy.deepcopy(dangerous_incident_objects[0])
        modified_dangerous_incident_object.probabilities = new_probabilities
        return modified_dangerous_incident_object

    def _identify_wpak_1_results_objects(self, camera_names_pair: Tuple[str, str]):
        camera_name_1, camera_name_2 = camera_names_pair
        homography_matrix =\
            np.array(self.cameras_set_homography_transforms_dict[camera_name_1][camera_name_2]['homography'])
        camera_1_objects_lower_points =\
            self._get_camera_objects_lower_points(self.single_camera_wpak_1_results[camera_name_1].anomaly_suspect_objects)
        camera_2_objects_lower_points =\
            self._get_camera_objects_lower_points(self.single_camera_wpak_1_results[camera_name_2].anomaly_suspect_objects)
        return self._indentify_objects_based_on_lower_points(camera_1_objects_lower_points,
                                                             camera_2_objects_lower_points, homography_matrix)

    def _identify_wpak_2_results_objects(self, camera_names_pair: Tuple[str, str]) -> Tuple[List[List[int]], List[float]]:
        camera_name_1, camera_name_2 = camera_names_pair
        homography_matrix =\
            np.array(self.cameras_set_homography_transforms_dict[camera_name_1][camera_name_2]['homography'])
        camera_1_objects_lower_points =\
            self._get_camera_objects_lower_points(self.single_camera_wpak_2_results[camera_name_1].dangerous_incident_objects)
        camera_2_objects_lower_points =\
            self._get_camera_objects_lower_points(self.single_camera_wpak_2_results[camera_name_2].dangerous_incident_objects)
        return self._indentify_objects_based_on_lower_points(camera_1_objects_lower_points,
                                                             camera_2_objects_lower_points, homography_matrix)

    def _indentify_objects_based_on_lower_points(self, camera_1_objects_lower_points: np.ndarray,
                                                 camera_2_objects_lower_points: np.ndarray,
                                                 homography_matrix: np.ndarray) -> Tuple[List[List[int]], List[float]]:
        if len(camera_1_objects_lower_points):
            transformed_camera_1_objects_lower_points =\
                cv.perspectiveTransform(np.float32(camera_1_objects_lower_points).reshape(-1, 1, 2),
                                        np.float32(homography_matrix)).reshape(-1, 2)
        else:
            transformed_camera_1_objects_lower_points = np.array([])
        distance_matrix, closeness_matrix =\
            self._get_distance_and_binary_closeness_matrix(transformed_camera_1_objects_lower_points,
                                                           camera_2_objects_lower_points)
        joined_camera_1_objects_nums = []
        joined_camera_2_objects_nums = []
        num_camera_1_objects, num_camera_2_objects = np.unravel_index(np.argsort(distance_matrix, axis=None),
                                                                      distance_matrix.shape)
        corresponding_objects_nums_pairs, correspondence_distances = [], []
        for num, num_camera_1_object in enumerate(num_camera_1_objects):
            num_camera_2_object = num_camera_2_objects[num]
            if num_camera_1_object in joined_camera_1_objects_nums or num_camera_2_object in joined_camera_2_objects_nums:
                continue
            joined_camera_1_objects_nums.append(num_camera_1_object)
            joined_camera_2_objects_nums.append(num_camera_2_object)
            if closeness_matrix[num_camera_1_object, num_camera_2_object]:
                corresponding_objects_nums_pairs.append([num_camera_1_object, num_camera_2_object])
                correspondence_distances.append(distance_matrix[num_camera_1_object, num_camera_2_object])
        return corresponding_objects_nums_pairs, correspondence_distances

    def _get_distance_and_binary_closeness_matrix(self, camera_1_objects_lower_points: np.ndarray,
                                                  camera_2_objects_lower_points: np.ndarray)\
            -> Tuple[np.ndarray, np.ndarray]:
        distance_matrix = np.zeros((len(camera_1_objects_lower_points) // 2, len(camera_2_objects_lower_points) // 2))
        closeness_matrix = np.zeros((len(camera_1_objects_lower_points) // 2, len(camera_2_objects_lower_points) // 2))
        camera_1_objects_left_lower_points = camera_1_objects_lower_points[::2]
        camera_1_objects_right_lower_points = camera_1_objects_lower_points[1:][::2]
        camera_2_objects_left_lower_points = camera_2_objects_lower_points[::2]
        camera_2_objects_right_lower_points = camera_2_objects_lower_points[1:][::2]
        for camera_1_object_num, camera_1_left_lower_point in enumerate(camera_1_objects_left_lower_points):
            camera_1_right_lower_point = camera_1_objects_right_lower_points[camera_1_object_num]
            for camera_2_object_num, camera_2_left_lower_point in enumerate(camera_2_objects_left_lower_points):
                camera_2_right_lower_point = camera_2_objects_right_lower_points[camera_2_object_num]
                distance, is_close = self._get_dis(camera_1_left_lower_point, camera_1_right_lower_point,
                                                   camera_2_left_lower_point, camera_2_right_lower_point)
                distance_matrix[camera_1_object_num, camera_2_object_num] = distance
                closeness_matrix[camera_1_object_num, camera_2_object_num] = is_close
        return distance_matrix, closeness_matrix

    @staticmethod
    def _get_camera_objects_lower_points(anomalous_or_dangerous_incident_objects: Union[List[AnomalySuspectObject],
                                                                                        List[DangerousIncidentObject]])\
            -> np.ndarray:
        objects_lower_points = []
        for obj in anomalous_or_dangerous_incident_objects:
            point_1 = [max(0., obj.yolo_ann.xc - obj.yolo_ann.w / 2), min(obj.yolo_ann.yc + obj.yolo_ann.h / 2, 1.)]
            point_2 = [min(obj.yolo_ann.xc + obj.yolo_ann.w / 2, 1.), min(obj.yolo_ann.yc + obj.yolo_ann.h / 2, 1.)]
            objects_lower_points.append(point_1)
            objects_lower_points.append(point_2)
        return np.array(objects_lower_points)

    def _get_dis(self, camera_1_left_lower_point, camera_1_right_lower_point, camera_2_left_lower_point,
                 camera_2_right_lower_point):
        distance = (np.sqrt(np.sum(np.square(camera_1_right_lower_point - camera_2_right_lower_point))) +
                    np.sqrt(np.sum(np.square(camera_1_left_lower_point - camera_2_left_lower_point)))) / 2.
        is_close = distance <= self.correspondence_distance_threshold
        return distance, is_close

    def _clean_identification_matrix_dict_based_on_objects_transitive_relation(self,
                                                                               anomaly_suspect_objects_identification_matrix_dict):
        return anomaly_suspect_objects_identification_matrix_dict

    @staticmethod
    def _get_box_area(yolo_ann: ObjYoloAnn):
        return yolo_ann.w * yolo_ann.h
