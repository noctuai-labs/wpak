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


@pytest.mark.parametrize('obj_yolo_ann_indices_and_images_tuple',
                         [lazy_fixture('obj_yolo_ann_indices_and_images_tuple_fixture_1'),
                          lazy_fixture('obj_yolo_ann_indices_and_images_tuple_fixture_2'),
                          lazy_fixture('obj_yolo_ann_indices_and_images_tuple_fixture_3')])
@pytest.mark.parametrize('video_path_captured_frames_list_tuple',
                         [lazy_fixture('video_path_captured_frames_list_tuple_fixture_1')])
def test_get_last_n_captured_frames_1(obj_yolo_ann_indices_and_images_tuple: ObjYoloAnnIndicesAndImagesTuple,
                                      video_path_captured_frames_list_tuple: VideoPathCapturedFramesListTuple):
    obj_yolo_ann = obj_yolo_ann_indices_and_images_tuple.obj_yolo_ann
    indices = obj_yolo_ann_indices_and_images_tuple.indices
    video_path = video_path_captured_frames_list_tuple.video_path
    captured_frames = video_path_captured_frames_list_tuple.captured_frames_list
    image_w, image_h = captured_frames[0].image.size
    object_w_in_image = min(obj_yolo_ann.w / 2, 1. - obj_yolo_ann.xc) + min(obj_yolo_ann.w / 2, obj_yolo_ann.xc)
    object_h_in_image = min(obj_yolo_ann.h / 2, 1. - obj_yolo_ann.yc) + min(obj_yolo_ann.h / 2, obj_yolo_ann.yc)
    images = create_images_list(width=int(image_w * object_w_in_image), height=int(image_h * object_h_in_image),
                                channel=3, number_of_frames=len(indices))
    simulation_camera = SimulationCamera(stream_path=video_path)
    frame_provider = FrameProvider(history_len=5, simulation_camera=simulation_camera)
    frame_provider.update()
    frame_provider_box_images = frame_provider.get_images_fragments(obj_yolo_ann=obj_yolo_ann, indices=indices)
    error_nums = []
    if not len(images) == len(frame_provider_box_images):
        error_nums.append(-1)
    for num, image in enumerate(images):
        if not (abs(image.size[0] - frame_provider_box_images[num].size[0]) <= 1 and
                abs(image.size[1] - frame_provider_box_images[num].size[1]) <= 1):
            error_nums.append(num)
    assert len(error_nums) == 0
