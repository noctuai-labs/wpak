import pytest
from typing import NamedTuple, List
from data_structures.wpak_dataclasses import CapturedFrame, TimeStamp, ObjYoloAnn


ObjYoloAnnIndicesAndImagesTuple = NamedTuple("ObjYoloAnnIndicesAndImagesTuple",
                                               [('obj_yolo_ann', ObjYoloAnn),
                                                ('indices', List[int])])


@pytest.fixture
def obj_yolo_ann_indices_and_images_tuple_fixture_1() -> ObjYoloAnnIndicesAndImagesTuple:
    xc = 0.7
    yc = 0.9
    w = 0.12
    h = 0.22
    obj_yolo_ann = ObjYoloAnn(class_id=0, xc=xc, yc=yc, w=w, h=h, conf=1.0)
    indices = [-4, -3, -2, -1]
    return ObjYoloAnnIndicesAndImagesTuple(obj_yolo_ann=obj_yolo_ann, indices=indices)


@pytest.fixture
def obj_yolo_ann_indices_and_images_tuple_fixture_2() -> ObjYoloAnnIndicesAndImagesTuple:
    xc = 0.7
    yc = 0.9
    w = 0.12
    h = 0.14
    obj_yolo_ann = ObjYoloAnn(class_id=0, xc=xc, yc=yc, w=w, h=h, conf=1.0)
    indices = [-4, -3, -2, -1]
    return ObjYoloAnnIndicesAndImagesTuple(obj_yolo_ann=obj_yolo_ann, indices=indices)


@pytest.fixture
def obj_yolo_ann_indices_and_images_tuple_fixture_3() -> ObjYoloAnnIndicesAndImagesTuple:
    xc = 0.7
    yc = 0.9
    w = 0.78
    h = 0.14
    obj_yolo_ann = ObjYoloAnn(class_id=0, xc=xc, yc=yc, w=w, h=h, conf=1.0)
    indices = [-4, -3, -2, -1]
    return ObjYoloAnnIndicesAndImagesTuple(obj_yolo_ann=obj_yolo_ann, indices=indices)
