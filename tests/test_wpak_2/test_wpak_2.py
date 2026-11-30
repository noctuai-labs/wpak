from PIL.Image import Image
import pytest
from pytest_lazyfixture import lazy_fixture
from tests.test_frame_provider.fixtures.video_path_captured_frames_list_tuple_fixtures import (
    VideoPathCapturedFramesListTuple
)
from data_structures.wpak_dataclasses import CapturedFrame, TimeStamp
from simulation_camera import SimulationCamera
from frame_provider import FrameProvider
from utils.utils import get_config, get_model_processor_config
from anomaly_models_processors.fire_and_smoke_anomaly_model_processor import FireAndSmokeAnomalyModelProcessor
from specific_models_processors.fire_and_smoke_specific_model_processor import FireAndSmokeSpecificModelProcessor
from wpak_1 import WPAK_1
from wpak_2 import WPAK_2
from wpak import WPAK


@pytest.mark.parametrize('video_path_captured_frames_list_tuple',
                         [lazy_fixture('video_path_captured_frames_list_tuple_fixture_1')])
def test_wpak_2(video_path_captured_frames_list_tuple: VideoPathCapturedFramesListTuple):
    video_path = video_path_captured_frames_list_tuple.video_path

    config = get_config(relative_config_path='tests/data/test_configs/config.yaml')
    simulation_camera = SimulationCamera(stream_path=video_path,
                                         no_zoom_update_frames_interval=1,
                                         history_len=5)
    frame_provider = FrameProvider(history_len=5, simulation_camera=simulation_camera)

    fire_and_smoke_anomaly_model_processor_config = \
        get_model_processor_config(processor_name='fire_and_smoke_anomaly_model_processor',
                                   relative_config_path='tests/data/test_configs/fire_and_smoke_anomaly_model_processor_config.yaml')
    fire_and_smoke_anomaly_model_processor = \
        FireAndSmokeAnomalyModelProcessor(config=fire_and_smoke_anomaly_model_processor_config)

    fire_and_smoke_specific_model_processor_config = \
        get_model_processor_config(processor_name='fire_and_smoke_specific_model_processor',
                                   relative_config_path='tests/data/test_configs/fire_and_smoke_specific_model_processor_config.yaml')
    fire_and_smoke_specific_model_processor = \
        FireAndSmokeSpecificModelProcessor(config=fire_and_smoke_specific_model_processor_config)


    detector_processor = None
    detector_based_anomaly_models_processors = {}
    whole_frame_based_anomaly_models_processors = {
        'fire_and_smoke_anomaly_model_processor': fire_and_smoke_anomaly_model_processor,
    }
    specific_models_processors = {
        'fire_and_smoke_specific_model_processor': fire_and_smoke_specific_model_processor,
        'har_specific_model_processor': None,
    }

    wpak_1 = WPAK_1(detector_processor, detector_based_anomaly_models_processors,
                    whole_frame_based_anomaly_models_processors, yolo_ann_class_ids=config.wpak_1.yolo_ann_class_ids)
    wpak_2 = WPAK_2(specific_models_processors_dict=specific_models_processors)
    wpak = WPAK(wpak_1, wpak_2)

    frame_provider.update()

    wpak_1_run_results = wpak.run_step_1(frame_provider)
    anomaly_suspect_objects = wpak_1_run_results.anomaly_suspect_objects
    wpak_1_time_stamp = wpak_1_run_results.time_stamp

    wpak_2_input = wpak.filter_anomaly_suspect_objects(wpak_1_run_results=wpak_1_run_results,
                                                       anomaly_thresholds=config.wpak.anomaly_thresholds)

    wpak_2_run_results = wpak.run_step_2(wpak_2_input)
    dangerous_incident_objects = wpak_2_run_results.dangerous_incident_objects
    wpak_2_time_stamp = wpak_2_run_results.time_stamp

    error_nums = []
    if not len(dangerous_incident_objects) == 1:
        error_nums.append(-1)

    fire_and_smoke_incident_object = dangerous_incident_objects[0]
    wpak_2_yolo_ann = fire_and_smoke_incident_object.yolo_ann
    specific_model_processor_name = fire_and_smoke_incident_object.specific_model_processor_name

    fire_smoke_anomaly_suspect_object = anomaly_suspect_objects[0]
    wpak_1_yolo_ann = fire_smoke_anomaly_suspect_object.yolo_ann

    if not (wpak_1_yolo_ann.class_id == -1 and wpak_2_yolo_ann.class_id == -1):
        error_nums.append(0)
    if not wpak_1_yolo_ann.h == wpak_2_yolo_ann.h:
        error_nums.append(1)
    if not wpak_1_yolo_ann.w == wpak_2_yolo_ann.w:
        error_nums.append(2)
    if not wpak_1_yolo_ann.xc == wpak_2_yolo_ann.xc:
        error_nums.append(3)
    if not wpak_1_yolo_ann.yc == wpak_2_yolo_ann.yc:
        error_nums.append(4)
    if not specific_model_processor_name == 'fire_and_smoke_specific_model_processor':
        error_nums.append(5)
    if not wpak_2_time_stamp == wpak_1_time_stamp:
        error_nums.append(6)
    assert len(error_nums) == 0


@pytest.mark.parametrize('exemplary_frame',
                         [lazy_fixture('exemplary_frame_fixture_1')])#, lazy_fixture('exemplary_frame_fixture_2'),
                          # lazy_fixture('exemplary_frame_fixture_3')])
@pytest.mark.parametrize('video_path_captured_frames_list_tuple',
                         [lazy_fixture('video_path_captured_frames_list_tuple_fixture_1')])
def test_2_wpak_2(exemplary_frame: Image, video_path_captured_frames_list_tuple: VideoPathCapturedFramesListTuple):
    video_path = video_path_captured_frames_list_tuple.video_path
    frame = CapturedFrame(image=exemplary_frame, time_stamp=TimeStamp())

    config = get_config(relative_config_path='tests/data/test_configs/config.yaml')
    simulation_camera = SimulationCamera(stream_path=video_path,
                                         no_zoom_update_frames_interval=1,
                                         history_len=5)
    frame_provider = FrameProvider(history_len=5, simulation_camera=simulation_camera)

    fire_and_smoke_anomaly_model_processor_config = \
        get_model_processor_config(processor_name='fire_and_smoke_anomaly_model_processor',
                                   relative_config_path='tests/data/test_configs/fire_and_smoke_anomaly_model_processor_config.yaml')
    fire_and_smoke_anomaly_model_processor = \
        FireAndSmokeAnomalyModelProcessor(config=fire_and_smoke_anomaly_model_processor_config)

    fire_and_smoke_specific_model_processor_config = \
        get_model_processor_config(processor_name='fire_and_smoke_specific_model_processor',
                                   relative_config_path='tests/data/test_configs/fire_and_smoke_specific_model_processor_config.yaml')
    fire_and_smoke_specific_model_processor = \
        FireAndSmokeSpecificModelProcessor(config=fire_and_smoke_specific_model_processor_config)


    detector_processor = None
    detector_based_anomaly_models_processors = {}
    whole_frame_based_anomaly_models_processors = {
        'fire_and_smoke_anomaly_model_processor': fire_and_smoke_anomaly_model_processor,
    }
    specific_models_processors = {
        'fire_and_smoke_specific_model_processor': fire_and_smoke_specific_model_processor,
        'har_specific_model_processor': None,
    }

    wpak_1 = WPAK_1(detector_processor, detector_based_anomaly_models_processors,
                    whole_frame_based_anomaly_models_processors, yolo_ann_class_ids=config.wpak_1.yolo_ann_class_ids)
    wpak_2 = WPAK_2(specific_models_processors_dict=specific_models_processors)
    wpak = WPAK(wpak_1, wpak_2)

    frame_provider.history = [frame]

    wpak_1_run_results = wpak.run_step_1(frame_provider)
    anomaly_suspect_objects = wpak_1_run_results.anomaly_suspect_objects
    wpak_1_time_stamp = wpak_1_run_results.time_stamp

    wpak_2_input = wpak.filter_anomaly_suspect_objects(wpak_1_run_results=wpak_1_run_results,
                                                       anomaly_thresholds=config.wpak.anomaly_thresholds)

    wpak_2_run_results = wpak.run_step_2(wpak_2_input)
    dangerous_incident_objects = wpak_2_run_results.dangerous_incident_objects
    wpak_2_time_stamp = wpak_2_run_results.time_stamp

    error_nums = []
    if not len(dangerous_incident_objects) == 1:
        error_nums.append(-1)

    fire_and_smoke_incident_object = dangerous_incident_objects[0]
    wpak_2_yolo_ann = fire_and_smoke_incident_object.yolo_ann
    specific_model_processor_name = fire_and_smoke_incident_object.specific_model_processor_name

    fire_smoke_anomaly_suspect_object = anomaly_suspect_objects[0]
    wpak_1_yolo_ann = fire_smoke_anomaly_suspect_object.yolo_ann

    if not (wpak_1_yolo_ann.class_id == -1 and wpak_2_yolo_ann.class_id == -1):
        error_nums.append(0)
    if not wpak_1_yolo_ann.h == wpak_2_yolo_ann.h:
        error_nums.append(1)
    if not wpak_1_yolo_ann.w == wpak_2_yolo_ann.w:
        error_nums.append(2)
    if not wpak_1_yolo_ann.xc == wpak_2_yolo_ann.xc:
        error_nums.append(3)
    if not wpak_1_yolo_ann.yc == wpak_2_yolo_ann.yc:
        error_nums.append(4)
    if not specific_model_processor_name == 'fire_and_smoke_specific_model_processor':
        error_nums.append(5)
    if not wpak_2_time_stamp == wpak_1_time_stamp:
        error_nums.append(6)
    assert len(error_nums) == 0

