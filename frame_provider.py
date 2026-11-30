import sys
from typing import List
from simulation_camera import SimulationCamera
from data_structures.wpak_dataclasses import ObjYoloAnn, CapturedFrame
from PIL.Image import Image


class FrameProvider:

    def __init__(self, history_len: int, simulation_camera: SimulationCamera):
        self.history_len = history_len
        self.simulation_camera = simulation_camera
        self.history = []

    def update(self, number_of_frames: int = None):
        if number_of_frames:
            self.history = self.simulation_camera.get_last_n_captured_frames(number_of_frames=number_of_frames)
        else:
            self.history = self.simulation_camera.get_last_n_captured_frames(number_of_frames=self.history_len)

    def get_image_fragment(self, obj_yolo_ann: ObjYoloAnn, index: int) -> Image:
        if index >= self.history_len or index < -self.history_len:
            sys.exit(f'too short frame provider history length for frame index {index}')
        xc, yc, w, h = obj_yolo_ann.xc, obj_yolo_ann.yc, obj_yolo_ann.w, obj_yolo_ann.h
        image = self.history[index].image
        image_width, image_height = image.size
        left = int(max(image_width * (xc - w / 2), 0))
        upper = int(max(image_height * (yc - h / 2), 0))
        right = int(min(image_width * (xc + w / 2), image_width))
        lower = int(min(image_height * (yc + h / 2), image_height))
        return image.crop((left, upper, right, lower))

    def get_images_fragments(self, obj_yolo_ann: ObjYoloAnn, indices: List[int]) -> List[Image]:
        images_fragments = []
        for ind in indices:
            images_fragments.append(self.get_image_fragment(obj_yolo_ann, ind))
        return images_fragments

    def __index__(self, index: int) -> CapturedFrame:
        if index >= self.history_len or index < -self.history_len:
            sys.exit(f'too short frame provider history length for frame index {index}')
        return self.history[index]
