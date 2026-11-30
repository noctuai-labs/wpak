import pytest
from pytest_lazyfixture import lazy_fixture
import numpy as np
from tests.test_frame_provider.fixtures.video_path_captured_frames_list_tuple_fixtures import (
    VideoPathCapturedFramesListTuple
)
from simulation_camera import SimulationCamera


@pytest.mark.parametrize('video_path_captured_frames_list_tuple', [lazy_fixture('video_path_captured_frames_list_tuple_fixture_1')])
def test_get_last_n_captured_frames_1(video_path_captured_frames_list_tuple: VideoPathCapturedFramesListTuple):
    video_path = video_path_captured_frames_list_tuple.video_path
    captured_frames_list = video_path_captured_frames_list_tuple.captured_frames_list
    simulation_camera = SimulationCamera(stream_path=video_path, no_zoom_update_frames_interval=1, history_len=5)
    simulation_captured_frames = simulation_camera.get_last_n_captured_frames(4)
    error_nums = []
    for num, simulation_captured_frame in enumerate(simulation_captured_frames):
        if not (simulation_captured_frame.image.size == captured_frames_list[num].image.size):
            error_nums.append(num)
        if not simulation_captured_frame.time_stamp.frame_number == captured_frames_list[num].time_stamp.frame_number:
            error_nums.append(num)
            print('here')
    simulation_captured_frames = simulation_camera.get_last_n_captured_frames(5)
    for num, simulation_captured_frame in enumerate(simulation_captured_frames):
        if not (simulation_captured_frame.image.size == captured_frames_list[num].image.size):
            error_nums.append(num)
        if not simulation_captured_frame.time_stamp.frame_number == captured_frames_list[num].time_stamp.frame_number:
            error_nums.append(num)
    assert len(error_nums) == 0
