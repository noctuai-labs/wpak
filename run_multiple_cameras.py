import os
import re
import json
from typing import List, Dict
from tqdm import tqdm

from anomaly_models_processors.appearance_embedding_clustering_anomaly_model_processor import \
    AppearanceEmbeddingCLusteringModelProcessor
from frame_provider import FrameProvider
from simulation_camera import SimulationCamera
from wpak import WPAK
from wpak_1 import WPAK_1
from wpak_2 import WPAK_2
from multiple_cameras_results_agregator import MultipleCamerasResultsAggregator
from data_structures.wpak_dataclasses import WPAKInferenceResult
import _pickle as cPickle
from datetime import timedelta
from utils.utils import get_config, get_model_processor_config

from anomaly_models_processors.fire_and_smoke_anomaly_model_processor import FireAndSmokeAnomalyModelProcessor
from anomaly_models_processors.har_anomaly_model_processor import HarAnomalyModelProcessor

from specific_models_processors.fire_and_smoke_specific_model_processor import FireAndSmokeSpecificModelProcessor
from specific_models_processors.har_specific_model_processor import HarSpecificModelProcessor

from detector_processors.yolov5_detector_processor import Yolov5DetectorProcessor


def run_multiple_cameras():
    config = get_config()
    simulation_cameras = {}
    frame_providers = {}
    wpaks = {}
    wpak_inference_results = {}
    aggregated_wpak_inference_results = {}

    with open(config.multiple_cameras_results_aggregator.cameras_set_homography_transforms_dict_file_path,
              "r") as infile:
        cameras_set_homography_transforms_dict = json.load(infile)
    multiple_cameras_results_aggregator = MultipleCamerasResultsAggregator(
        cameras_set_homography_transforms_dict=cameras_set_homography_transforms_dict,
        delta_t_1=timedelta(milliseconds=config.multiple_cameras_results_aggregator.delta_t_1_in_milliseconds),
        delta_t_2=timedelta(milliseconds=config.multiple_cameras_results_aggregator.delta_t_1_in_milliseconds),
        volume_weights_power=config.multiple_cameras_results_aggregator.volume_weights_power,
        average_power=config.multiple_cameras_results_aggregator.average_power,
        correspondence_distance_threshold=config.multiple_cameras_results_aggregator.correspondence_distance_threshold
    )

    for camera_name, stream_path in config.multiple_cameras_results_aggregator.stream_paths.items():
        simulation_cameras[camera_name] = SimulationCamera(stream_path=stream_path,
                                             no_zoom_update_frames_interval=config.simulation_camera.no_zoom_update_frames_interval,
                                             history_len=config.simulation_camera.history_len)
        frame_providers[camera_name] = FrameProvider(history_len=config.frame_provider.history_len,
                                                     simulation_camera=simulation_cameras[camera_name])

        # appearance_embedding_clustering_processor_config = \
        #     get_model_processor_config(processor_name='appearance_embedding_clustering_processor')
        # appearance_embedding_clustering_processor = \
        # AppearanceEmbeddingCLusteringModelProcessor(config=appearance_embedding_clustering_processor_config)

        # fire_and_smoke_anomaly_model_processor_config =\
        #     get_model_processor_config(processor_name='fire_and_smoke_anomaly_model_processor')
        # fire_and_smoke_anomaly_model_processor =\
        #     FireAndSmokeAnomalyModelProcessor(config=fire_and_smoke_anomaly_model_processor_config)

        har_anomaly_model_processor_config = \
            get_model_processor_config(processor_name='har_anomaly_model_processor')
        har_anomaly_model_processor = \
            HarAnomalyModelProcessor(config=har_anomaly_model_processor_config)

        # fire_and_smoke_specific_model_processor_config = \
        #     get_model_processor_config(processor_name='fire_and_smoke_specific_model_processor')
        # fire_and_smoke_specific_model_processor = \
        #     FireAndSmokeSpecificModelProcessor(config=fire_and_smoke_specific_model_processor_config)

        har_specific_model_processor_config = \
            get_model_processor_config(processor_name='har_specific_model_processor')
        har_specific_model_processor = \
            HarSpecificModelProcessor(config=har_specific_model_processor_config)

        yolov5_detector_processor_config = get_model_processor_config('yolov5_detector_processor')
        yolov5_detector_processor = Yolov5DetectorProcessor(config=yolov5_detector_processor_config)
        detector_based_anomaly_models_processors = {
            'har_anomaly_model_processor': har_anomaly_model_processor,
            # 'appearance_embedding_clustering_processor': appearance_embedding_clustering_processor
            # 'detector_object_appearance_anomaly_model_processor': None,
            # 'non_human_motion_anomaly_model_processor': None,
        }  # TODO add here new detector_based_anomaly_model_processor
        whole_frame_based_anomaly_models_processors = {
            # 'fire_and_smoke_anomaly_model_processor': fire_and_smoke_anomaly_model_processor,
        }  # TODO add here new whole_frame_based_anomaly_model_processor
        specific_models_processors = {
            # 'fire_and_smoke_specific_model_processor': fire_and_smoke_specific_model_processor,
            'har_specific_model_processor': har_specific_model_processor,
        }  # TODO add here new specific_model_processor

        wpak_1 = WPAK_1(yolov5_detector_processor, detector_based_anomaly_models_processors,
                        whole_frame_based_anomaly_models_processors, yolo_ann_class_ids=config.wpak_1.yolo_ann_class_ids,
                        modify_confidences_with_previous_detections=config.wpak_1.modify_confidences_with_previous_detections)
        wpak_2 = WPAK_2(specific_models_processors)
        wpaks[camera_name] = WPAK(wpak_1, wpak_2)

        wpak_inference_results[camera_name] = WPAKInferenceResult(wpak_version_name=config.wpak.wpak_version_name,
                                                    simulation_name=os.path.split(stream_path)[-1][:-4],
                                                    wpak_version_description=config.wpak.wpak_version_description,
                                                    simulation_description=config.wpak.simulation_description,
                                                    wpak_1_results=[], wpak_2_results=[])
        aggregated_wpak_inference_results[camera_name] = WPAKInferenceResult(wpak_version_name=config.wpak.wpak_version_name,
                                                    simulation_name=os.path.split(stream_path)[-1][:-4],
                                                    wpak_version_description=config.wpak.wpak_version_description,
                                                    simulation_description=config.wpak.simulation_description,
                                                    wpak_1_results=[], wpak_2_results=[])

    while any(simulation_camera.is_active() for simulation_camera in simulation_cameras.values()):
        wpak_1_run_results = {}
        wpak_2_run_results = {}
        for camera_name in config.multiple_cameras_results_aggregator.stream_paths.keys():
            if simulation_cameras[camera_name].is_active():
                frame_providers[camera_name].update()

                wpak_1_run_results[camera_name] = wpaks[camera_name].run_step_1(frame_providers[camera_name])
                multiple_cameras_results_aggregator.update_single_camera_wpak_1_results(
                    camera_name=camera_name,
                    camera_wpak_1_results=wpak_1_run_results[camera_name],
                )

        aggregated_wpak_1_results_dict = multiple_cameras_results_aggregator.get_multiple_cameras_wpak_1_results()
        for camera_name, original_wpak_1_results in wpak_1_run_results.items():
            if not camera_name in aggregated_wpak_1_results_dict.keys():
                aggregated_wpak_1_results_dict[camera_name] = original_wpak_1_results
            wpak_inference_results[camera_name].wpak_1_results.append(wpak_1_run_results[camera_name])
            aggregated_wpak_inference_results[camera_name].wpak_1_results.append(aggregated_wpak_1_results_dict[camera_name])

        for camera_name in config.multiple_cameras_results_aggregator.stream_paths.keys():
            if simulation_cameras[camera_name].is_active():

                anomaly_suspect_object_to_zoom = wpaks[camera_name].get_anomaly_object_to_zoom_if_recommended(aggregated_wpak_1_results_dict[camera_name]) #TODO in wpak

                if anomaly_suspect_object_to_zoom:
                    simulation_cameras[camera_name].make_zoom_and_wait_until_camera_is_zoomed(anomaly_suspect_object_to_zoom.yolo_ann)    #TODO in simulation_camera
                    remain_zoomed = True
                    while remain_zoomed:

                        frame_providers[camera_name].update()

                        wpak_2_input = wpaks[camera_name].create_wpak_2_input_after_zoom(anomaly_suspect_object_to_zoom,
                                                                                         frame_providers[camera_name])
                        wpak_2_run_results[camera_name] = wpaks[camera_name].run_step_2(wpak_2_input)
                        wpak_inference_results[camera_name].wpak_2_results.append(wpak_2_run_results[camera_name])

                        remain_zoomed = wpaks[camera_name].decide_if_remain_zoomed(
                            aggregated_wpak_1_results_dict[camera_name], wpak_2_run_results[camera_name])    #TODO in wpak

                    simulation_cameras[camera_name].return_to_base_camera_state_and_wait_until_done()
                else:
                    wpak_2_input = wpaks[camera_name].filter_anomaly_suspect_objects(
                        wpak_1_run_results=aggregated_wpak_1_results_dict[camera_name],
                        anomaly_thresholds=config.wpak.anomaly_thresholds)
                    wpak_2_run_results[camera_name] = wpaks[camera_name].run_step_2(wpak_2_input)
                    multiple_cameras_results_aggregator.update_single_camera_wpak_2_results(
                        camera_name=camera_name,
                        camera_wpak_2_results=wpak_2_run_results[camera_name],
                    )

        aggregated_wpak_2_results_dict = multiple_cameras_results_aggregator.get_multiple_cameras_wpak_2_results()
        for camera_name, original_wpak_2_results in wpak_2_run_results.items():
            if not camera_name in aggregated_wpak_2_results_dict.keys():
                aggregated_wpak_2_results_dict[camera_name] = original_wpak_2_results
            wpak_inference_results[camera_name].wpak_2_results.append(wpak_2_run_results[camera_name])
            aggregated_wpak_inference_results[camera_name].wpak_2_results.append(
                aggregated_wpak_2_results_dict[camera_name])

    for camera_name in config.multiple_cameras_results_aggregator.stream_paths.keys():
        wpak_results_pkl_path = os.path.join(config.wpak.wpak_inference_result_dir,
                                             f'{os.path.split(config.multiple_cameras_results_aggregator.stream_paths[camera_name])[-1][:-4]}.pkl')
        with open(wpak_results_pkl_path, 'wb') as output_file:
            cPickle.dump(wpak_inference_results[camera_name], output_file)

        aggregated_wpak_results_pkl_path = os.path.join(config.wpak.wpak_inference_result_dir,
                                             f'aggregated_{os.path.split(config.multiple_cameras_results_aggregator.stream_paths[camera_name])[-1][:-4]}.pkl')
        with open(aggregated_wpak_results_pkl_path, 'wb') as output_file:
            cPickle.dump(aggregated_wpak_inference_results[camera_name], output_file)


if __name__ == "__main__":
    run_multiple_cameras()
