import numpy as np
import pytest
from pytest_lazyfixture import lazy_fixture
from tests.test_frame_provider.fixtures.obj_yolo_ann_indices_and_images_tuple_fixtures import (
    ObjYoloAnnIndicesAndImagesTuple
)
from tests.test_frame_provider.fixtures.video_path_captured_frames_list_tuple_fixtures import (
    VideoPathCapturedFramesListTuple
)
from tests.test_frame_provider.fixtures.utils import create_images_list
from simulation_camera import SimulationCamera
from frame_provider import FrameProvider
from utils.utils import get_config, get_model_processor_config
from anomaly_models_processors.fire_and_smoke_anomaly_model_processor import FireAndSmokeAnomalyModelProcessor
from wpak_1 import WPAK_1
from wpak import WPAK


@pytest.mark.parametrize('video_path_captured_frames_list_tuple',
                         [lazy_fixture('video_path_captured_frames_list_tuple_fixture_1')])
def test_wpak_1(video_path_captured_frames_list_tuple: VideoPathCapturedFramesListTuple):
    video_path = video_path_captured_frames_list_tuple.video_path
    captured_frames = video_path_captured_frames_list_tuple.captured_frames_list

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

    detector_processor = None
    detector_based_anomaly_models_processors = {}
    whole_frame_based_anomaly_models_processors = {
        'fire_and_smoke_anomaly_model_processor': fire_and_smoke_anomaly_model_processor,
    }
    wpak_1 = WPAK_1(detector_processor, detector_based_anomaly_models_processors,
                    whole_frame_based_anomaly_models_processors, yolo_ann_class_ids=config.wpak_1.yolo_ann_class_ids)
    wpak_2 = None
    wpak = WPAK(wpak_1, wpak_2)

    frame_provider.update()
    wpak_1_run_results = wpak.run_step_1(frame_provider)
    anomaly_suspect_objects = wpak_1_run_results.anomaly_suspect_objects
    error_nums = []
    if not len(anomaly_suspect_objects) == 1:
        error_nums.append(-1)
    fire_smoke_anomaly_suspect_object = anomaly_suspect_objects[0]
    yolo_ann = fire_smoke_anomaly_suspect_object.yolo_ann
    anomaly_model_processor_name = fire_smoke_anomaly_suspect_object.anomaly_model_processor_name
    anomality = fire_smoke_anomaly_suspect_object.anomality
    specific_model_inputs = fire_smoke_anomaly_suspect_object.specific_models_inputs
    if not yolo_ann.class_id == -1:
        error_nums.append(0)
    if not 0 < yolo_ann.h <= 1:
        error_nums.append(1)
    if not 0 < yolo_ann.w <= 1:
        error_nums.append(2)
    if not anomaly_model_processor_name == 'fire_and_smoke_anomaly_model_processor':
        error_nums.append(3)
    if not 0 <= anomality <= 1:
        error_nums.append(4)

    assert len(error_nums) == 0
