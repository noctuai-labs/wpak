import pytest
from typing import NamedTuple, List
from tests.test_frame_provider.fixtures.utils import create_video_with_random_frames_and_get_its_path_and_images
from data_structures.wpak_dataclasses import CapturedFrame, TimeStamp


VideoPathCapturedFramesListTuple = NamedTuple("VideoPathCapturedFramesListTuple",
                                               [('video_path', str),
                                                ('captured_frames_list', List[CapturedFrame])])


@pytest.fixture
def video_path_captured_frames_list_tuple_fixture_1() -> VideoPathCapturedFramesListTuple:
    video_file_name = 'video_path_captured_frames_list_tuple_fixture_1_video'
    width = 1280
    height = 720
    channel = 3
    fps = 30
    number_of_frames = 10
    video_path, images = create_video_with_random_frames_and_get_its_path_and_images(video_file_name, width, height, channel, fps,
                                                                  number_of_frames)
    captured_frames = [CapturedFrame(image=image, time_stamp=TimeStamp(frame_number=i)) for i, image in
                       enumerate(images)]
    return VideoPathCapturedFramesListTuple(video_path=video_path, captured_frames_list=captured_frames)
