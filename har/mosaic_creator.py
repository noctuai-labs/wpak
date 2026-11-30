import numpy as np
import cv2 as cv
from typing import List, Tuple, Dict
from data_structures.wpak_dataclasses import ObjYoloAnn
from PIL.Image import Image


class MosaicCreator:

    def __init__(self, mosaic_square_size: int, mosaic_width_in_squares: int, mosaic_height_in_squares: int):
        self.mosaic_square_size = mosaic_square_size
        self.mosaic_width = mosaic_square_size * mosaic_width_in_squares
        self.mosaic_height = mosaic_square_size * mosaic_height_in_squares
        self.normalized_original_bounding_boxes = list()
        self.corresponding_mosaic_bounding_boxes = list()
        self.frame_height, self.frame_width = 0, 0
        self.poses_nums_in_boxes = {}

    def create_mosaic(self, objects_images: List[Image], obj_yolo_anns: List[ObjYoloAnn]) -> np.ndarray:
        self.normalized_original_bounding_boxes = self._get_normalized_bounding_boxes_from_obj_yolo_anns(obj_yolo_anns)
        rescaled_boxes_images, rescaled_bounding_boxes_sizes =\
            self._rescale_boxes_and_images(self.normalized_original_bounding_boxes, objects_images)
        self.corresponding_mosaic_bounding_boxes = self._set_bounding_boxes_in_mosaic(rescaled_bounding_boxes_sizes)
        mosaic_image = self._create_mosaic_image_array(rescaled_boxes_images, self.corresponding_mosaic_bounding_boxes)

        return mosaic_image

    def get_original_image_multi_pose(self, multi_pose: np.ndarray) -> Tuple[np.ndarray, List[int]]:
        """
        returns:
        - array with poses found in mosaic with coordinates corresponding to original image normalized to [0, 1]x[0, 1]
        - correspondind to those poses bounding boxes (and consequently obj_yolo_ans) indices
        """
        self.poses_nums_in_boxes = self._associate_single_poses_with_boxes(multi_pose)
        transformed_multi_pose = []
        corresponding_boxes_nums = []
        for box_num, pose_num in self.poses_nums_in_boxes.items():
            mosaic_box = self.corresponding_mosaic_bounding_boxes[box_num]
            pose = multi_pose[pose_num]
            transformed_multi_pose.append(self._get_transformed_pose(pose, mosaic_box,
                                                                     self.normalized_original_bounding_boxes[box_num]))
            corresponding_boxes_nums.append(box_num)
        return np.array(transformed_multi_pose), corresponding_boxes_nums

    def _get_normalized_bounding_boxes_from_obj_yolo_anns(self, obj_yolo_anns: List[ObjYoloAnn]) -> List[List[float]]:
        bounding_boxes = []
        for obj_yolo_ann in obj_yolo_anns:
            x1 = obj_yolo_ann.xc - obj_yolo_ann.w / 2
            y1 = obj_yolo_ann.yc - obj_yolo_ann.h / 2
            w = obj_yolo_ann.w
            h = obj_yolo_ann.h
            bounding_boxes.append([x1, y1, w, h])
        return bounding_boxes

    def _rescale_boxes_and_images(self, bounding_boxes: List[List[float]], bounding_boxes_images: List[Image])\
            -> Tuple[List[Image], List[Tuple[int, int]]]:
        """
        rescales bounding_boxes_images to make their size suitable for the single mosaic square
        """
        rescaled_bounding_boxes_images = []
        box_sizes = []
        for num, original_box in enumerate(bounding_boxes):
            original_box_w, original_box_h = original_box[2:]
            if original_box_w >= original_box_h:
                dim = (self.mosaic_square_size,
                       int(self.mosaic_square_size * original_box_h / original_box_w))
            else:
                dim = (int(self.mosaic_square_size * original_box_w / original_box_h),
                       self.mosaic_square_size)
            box_sizes.append(dim)
            rescaled_bounding_boxes_images.append(cv.resize(np.array(bounding_boxes_images[num]), dim,
                                                            interpolation=cv.INTER_AREA))
        return rescaled_bounding_boxes_images, box_sizes

    def _set_bounding_boxes_in_mosaic(self, rescaled_bounding_boxes_sizes: List[Tuple[int, int]]) -> List[List[int]]:
        mosaic_bounding_boxes = []
        box_places = [[0, 0], [0, 1], [1, 0], [1, 1]][:len(rescaled_bounding_boxes_sizes)]
        for box_num, size in enumerate(rescaled_bounding_boxes_sizes):
            if size[0] > size[1]:
                h_shift = int((size[0] - size[1]) / 2)
                mosaic_box = [box_places[box_num][0] * self.mosaic_square_size,
                              box_places[box_num][1] * self.mosaic_square_size + h_shift, size[0], size[1]]
            else:
                w_shift = int((size[1] - size[0]) / 2)
                mosaic_box = [box_places[box_num][0] * self.mosaic_square_size + w_shift,
                              box_places[box_num][1] * self.mosaic_square_size, size[0], size[1]]
            mosaic_bounding_boxes.append(mosaic_box)
        return mosaic_bounding_boxes

    def _create_mosaic_image_array(self, bounding_boxes_images: List[Image], mosaic_bounding_boxes: List[List[int]])\
            -> np.ndarray:
        mosaic_image = np.zeros((self.mosaic_height, self.mosaic_width, 3), dtype=np.uint8)
        for num, box in enumerate(mosaic_bounding_boxes):
            mosaic_image[box[1]: box[1] + box[3], box[0]: box[0] + box[2], :] = bounding_boxes_images[num]
        return mosaic_image

    def _associate_single_poses_with_boxes(self, multi_pose: np.ndarray) -> Dict[int, int]:
        """
        returns dict with:
        key - box index in original and corresponding mosaic bounding boxes lists
        value - pose index in multipose array
        """
        poses_nums_in_boxes = {}
        for box_num, mosaic_box in enumerate(self.corresponding_mosaic_bounding_boxes):
            poses_nums_in_box = []
            for num_pose, pose in enumerate(multi_pose):
                if self._is_pose_in_mosaic_box(pose, mosaic_box):
                    poses_nums_in_box.append(num_pose)
            if len(poses_nums_in_box) >= 1:
                poses_nums_in_boxes[box_num] = self._choose_biggest_confidence_pose_for_box(poses_nums_in_box,
                                                                                            multi_pose)
        return poses_nums_in_boxes

    @staticmethod
    def _choose_biggest_confidence_pose_for_box(poses_nums_in_box: List[int], multi_pose: np.ndarray) -> int:
        highest_pose_confidence, highest_confidence_pose_num = 0, -1
        for pose_num in poses_nums_in_box:
            confidence = np.sum(multi_pose[pose_num][:, 2])
            if confidence > highest_pose_confidence:
                highest_pose_confidence = confidence
                highest_confidence_pose_num = pose_num
        return highest_confidence_pose_num

    def _is_pose_in_mosaic_box(self, pose: np.ndarray, mosaic_box: List[int]) -> bool:
        num_estimated_points = 0
        num_estimated_points_in_mosaic_box = 0
        for i in range(len(pose)):
            is_point_estimated = pose[i, 2] > 0
            if is_point_estimated:
                num_estimated_points += 1
                point = (pose[i, 0] * self.mosaic_width, pose[i, 1] * self.mosaic_height)
                is_x_coordinate_inside = mosaic_box[0] < point[0] < mosaic_box[0] + mosaic_box[2]
                is_y_coordinate_inside = mosaic_box[1] < point[1] < mosaic_box[1] + mosaic_box[3]
                if is_x_coordinate_inside and is_y_coordinate_inside:
                    num_estimated_points_in_mosaic_box += 1
        is_pose_in_mosaic_box = (num_estimated_points_in_mosaic_box / num_estimated_points) > 0.8
        return is_pose_in_mosaic_box

    def _get_transformed_pose(self, pose: np.ndarray, mosaic_box: List[int], normalized_original_box: List[float])\
            -> np.ndarray:
        normalized_mosaic_box = [mosaic_box[0] / self.mosaic_width, mosaic_box[1] / self.mosaic_height,
                                 mosaic_box[2] / self.mosaic_width, mosaic_box[3] / self.mosaic_height]

        pose[:, 0][pose[:, 2] > 0] -= normalized_mosaic_box[0]
        pose[:, 0][pose[:, 2] > 0] /= normalized_mosaic_box[2]
        pose[:, 0][pose[:, 2] > 0] *= normalized_original_box[2]
        pose[:, 0][pose[:, 2] > 0] += normalized_original_box[0]

        pose[:, 1][pose[:, 2] > 0] -= normalized_mosaic_box[1]
        pose[:, 1][pose[:, 2] > 0] /= normalized_mosaic_box[3]
        pose[:, 1][pose[:, 2] > 0] *= normalized_original_box[3]
        pose[:, 1][pose[:, 2] > 0] += normalized_original_box[1]

        return pose
