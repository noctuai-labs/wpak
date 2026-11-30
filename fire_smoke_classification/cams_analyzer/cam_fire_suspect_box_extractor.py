import cv2 as cv
import numpy as np
import imutils
from PIL.Image import Image


class CamFireSuspectBoxExtractor:

    def __init__(self, threshold_cam_median_multiplier: float):
        self.cam_box_cutter = CamBoxCutter(threshold_cam_median_multiplier)
        
    def extract_close_look_box(self, original_image: Image, cams):
        cam = self._create_cam(cams)
        close_look_box_coordinates = self.cam_box_cutter.get_coordinates_of_fire_suspect_box(original_image, cam)
        return close_look_box_coordinates

    def _create_cam(self, cams):
        cam = np.maximum(cams[0], cams[1])
        cam = cam - np.min(cam)
        cam = cam / np.max(cam)
        return np.uint8(255 * cam)


class CamBoxCutter:

    def __init__(self, thresholded_cam_median_multiplier):
        self.thresholded_cam_median_multiplier = thresholded_cam_median_multiplier

    def get_coordinates_of_fire_suspect_box(self, original_frame, cam):
        cam_h, cam_w = np.shape(cam)
        thresholded_cam = self._get_thresholded_frame(cam, self.thresholded_cam_median_multiplier * np.median(cam))
        thresholded_cam = cv.dilate(thresholded_cam, None, iterations=1)
        biggest_contour = self._get_biggest_contour(thresholded_cam)
        if biggest_contour is None:
            return None
        biggest_box = Box(cv.boundingRect(biggest_contour))
        frame_w, frame_h = original_frame.size
        return biggest_box.get_frame_coordinates(frame_h, frame_w, cam_h, cam_w)

    def _get_thresholded_frame(self, frame, threshold):
        up = frame > threshold
        thresholded_img = np.zeros_like(frame)
        thresholded_img[up] = 255
        return thresholded_img

    def _get_biggest_contour(self, subtracted_frame):
        contours = cv.findContours(
            subtracted_frame, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        contours_grab = imutils.grab_contours(contours)
        biggest_contour = None
        if len(contours_grab) > 0:
            biggest_contour = contours_grab[0]
            biggest_contour_area = cv.contourArea(contours_grab[0])
        for contour in contours_grab:
            contour_area = cv.contourArea(contour)
            if contour_area > biggest_contour_area:
                biggest_contour = contour
                biggest_contour_area = contour_area
        return biggest_contour


class Box:

    def __init__(self, contour_rectangle):
        self.x1, self.y1, self.w, self.h = contour_rectangle
        self.y2 = self.y1 + self.h
        self.x2 = self.x1 + self.w

    def get_coordinates(self):
        return self.y1, self.x1, self.y2, self.x2

    def get_frame_coordinates(self, frame_h, frame_w, cam_h, cam_w):
        y1 = (frame_h * self.y1) // cam_h
        x1 = (frame_w * self.x1) // cam_w
        y2 = (frame_h * self.y2) // cam_h - 1
        x2 = (frame_w * self.x2) // cam_w - 1
        return y1, x1, y2, x2
