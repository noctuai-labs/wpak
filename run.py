import os
import re
from typing import List

from tqdm import tqdm

from anomaly_models_processors.appearance_embedding_clustering_anomaly_model_processor import \
    AppearanceEmbeddingCLusteringModelProcessor
from frame_provider import FrameProvider
from simulation_camera import SimulationCamera
from wpak import WPAK
from wpak_1 import WPAK_1
from wpak_2 import WPAK_2
from data_structures.wpak_dataclasses import WPAKInferenceResult
import _pickle as cPickle
from utils.utils import get_config, get_model_processor_config

from anomaly_models_processors.fire_and_smoke_anomaly_model_processor import FireAndSmokeAnomalyModelProcessor
from anomaly_models_processors.har_anomaly_model_processor import HarAnomalyModelProcessor

from specific_models_processors.fire_and_smoke_specific_model_processor import FireAndSmokeSpecificModelProcessor
from specific_models_processors.har_specific_model_processor import HarSpecificModelProcessor

from detector_processors.yolov5_detector_processor import Yolov5DetectorProcessor


def run(stream_path=None):
    config = get_config()
    if stream_path:
        config.simulation_camera.stream_path = stream_path

    simulation_camera = SimulationCamera(stream_path=config.simulation_camera.stream_path,
                                         no_zoom_update_frames_interval=config.simulation_camera.no_zoom_update_frames_interval,
                                         history_len=config.simulation_camera.history_len)
    frame_provider = FrameProvider(history_len=config.frame_provider.history_len, simulation_camera=simulation_camera)

    # appearance_embedding_clustering_processor_config = \
    #     get_model_processor_config(processor_name='appearance_embedding_clustering_processor')
    # appearance_embedding_clustering_processor = \
    #     AppearanceEmbeddingCLusteringModelProcessor(config=appearance_embedding_clustering_processor_config)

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
    wpak = WPAK(wpak_1, wpak_2)

    wpak_inference_result = WPAKInferenceResult(wpak_version_name=config.wpak.wpak_version_name,
                                                simulation_name=os.path.split(config.simulation_camera.stream_path)[-1][:-4],
                                                wpak_version_description=config.wpak.wpak_version_description,
                                                simulation_description=config.wpak.simulation_description,
                                                wpak_1_results=[], wpak_2_results=[])

    while simulation_camera.is_active():
        frame_provider.update()

        wpak_1_run_results = wpak.run_step_1(frame_provider)
        wpak_inference_result.wpak_1_results.append(wpak_1_run_results)

        anomaly_suspect_object_to_zoom = wpak.get_anomaly_object_to_zoom_if_recommended(wpak_1_run_results) #TODO in wpak

        if anomaly_suspect_object_to_zoom:
            simulation_camera.make_zoom_and_wait_until_camera_is_zoomed(anomaly_suspect_object_to_zoom.yolo_ann)    #TODO in simulation_camera
            remain_zoomed = True
            while remain_zoomed:

                frame_provider.update()

                wpak_2_input = wpak.create_wpak_2_input_after_zoom(anomaly_suspect_object_to_zoom, frame_provider)
                wpak_2_run_results = wpak.run_step_2(wpak_2_input)
                wpak_inference_result.wpak_2_results.append(wpak_2_run_results)

                remain_zoomed = wpak.decide_if_remain_zoomed(wpak_1_run_results, wpak_2_run_results)    #TODO in wpak

            simulation_camera.return_to_base_camera_state_and_wait_until_done()
        else:
            wpak_2_input = wpak.filter_anomaly_suspect_objects(wpak_1_run_results=wpak_1_run_results,
                                                               anomaly_thresholds=config.wpak.anomaly_thresholds)
            wpak_2_run_results = wpak.run_step_2(wpak_2_input)

            wpak_inference_result.wpak_2_results.append(wpak_2_run_results)

    wpak_results_pkl_path = os.path.join(config.wpak.wpak_inference_result_dir,
                                         f'{os.path.split(config.simulation_camera.stream_path)[-1][:-4]}.pkl')
    with open(wpak_results_pkl_path, 'wb') as output_file:
        cPickle.dump(wpak_inference_result, output_file)


if __name__ == "__main__":
    def list_files_recursively(source_dir_path: str) -> List[str]:
        file_paths = []
        for root_path, dirs_basename, files_basename in os.walk(source_dir_path):
            file_paths += [os.path.join(root_path, file_basename) for file_basename in files_basename]
        return file_paths

    # videos_dir = 'data/1.7/Neutral/Mix-Humans'
    # videos_dir = 'data/FireAndSmokePartOf1.7'
    # videos_dir = 'data/1.8/Anomaly/Motion/Human'
    # videos_dir = 'data/1.8/Neutral'
    # video_regex_path_pattern = r'.+/Videos/[0-9a-zA-Z_-]+\.mp4$'  # Look for mp4 files with parent directory named 'Videos'
    #
    # video_paths = list_files_recursively(
    #     source_dir_path=videos_dir
    # )
    # stream_paths = [path for path in video_paths if re.search(video_regex_path_pattern, path)]

    # stream_paths = [os.path.join(videos_dir, video_name) for video_name in os.listdir(videos_dir)]
    # stream_paths = ['data/Anomaly_Appearance_Human_Mix-Humans_Yellow-Suit_Walking_No-Precipitation-Light_Cam1948_h329_0005.mp4']

    # if len(stream_paths) > 0:
    #     for stream_path in tqdm(stream_paths):
    #         run(stream_path)
    # else:
    #     run()
    run()
