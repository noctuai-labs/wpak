import pytest
import random
import numpy as np
from typing import NamedTuple, List
from tests.test_frame_provider.fixtures.utils import create_images_list
from data_structures.wpak_dataclasses import CapturedFrame, TimeStamp, ObjYoloAnn
from PIL import Image


ObjYoloAnnIndicesAndImagesTuple = NamedTuple("ObjYoloAnnIndicesAndImagesTuple",
                                               [('obj_yolo_ann', ObjYoloAnn),
                                                ('indices', List[int])])


@pytest.fixture
def exemplary_frame_fixture_1() -> Image.Image:
    return Image.open("tests/data/test_images/293.jpg")


@pytest.fixture
def exemplary_frame_fixture_2() -> Image.Image:
    return Image.open("tests/data/test_images/1008.jpg")


@pytest.fixture
def exemplary_frame_fixture_3() -> Image.Image:
    return Image.open("tests/data/test_images/_91753989_capture.jpg")
