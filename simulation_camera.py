import cv2
from datetime import datetime
from typing import List
from data_structures.wpak_dataclasses import CameraState, CapturedFrame, ObjYoloAnn, TimeStamp
from PIL import Image


class SimulationCamera:

    def __init__(self, stream_path: str = None, no_zoom_update_frames_interval: int = 1, history_len: int = 4):
        self.no_zoom_update_frames_interval = no_zoom_update_frames_interval  # number of frames after new update (without zoom) is expected
        self.history_len = history_len
        self.base_state: CameraState = None      #TODO
        self.stream = cv2.VideoCapture(stream_path)
        self.ret, self.frame = self.stream.read()
        self.frame_number = 0
        self.after_camera_move = False
        self.history = []

    def is_active(self) -> bool:    #TODO for non-video simulation
        # print('checking if simulation_camera is active')
        return self.ret

    def make_zoom_and_wait_until_camera_is_zoomed(self, obj_yolo_ann: ObjYoloAnn):  #TODO for non-video simulation
        print('making zoom')
        self.after_camera_move = True

    def return_to_base_camera_state_and_wait_until_done(self):  #TODO for non-video simulation
        print('return_to_base_camera_state')
        self.after_camera_move = True

    def get_last_n_captured_frames(self, number_of_frames: int) -> List[CapturedFrame]:
        # print(f'getting last {number_of_frames} frames from simulation camera stream')
        if self.after_camera_move:
            number_of_simulation_new_frames = number_of_frames
            self.after_camera_move = False
        elif len(self.history) + self.no_zoom_update_frames_interval < number_of_frames:
            number_of_simulation_new_frames = number_of_frames - len(self.history)
        else:
            number_of_simulation_new_frames = self.no_zoom_update_frames_interval
        simulation_new_frames_num = 0

        while simulation_new_frames_num < number_of_simulation_new_frames and self.ret:
            time_stamp = TimeStamp(datetime=datetime.now(), frame_number=self.frame_number)
            self.history.append(CapturedFrame(image=Image.fromarray(self.frame), time_stamp=time_stamp))
            self.ret, self.frame = self.stream.read()
            simulation_new_frames_num += 1
            self.frame_number += 1

        if simulation_new_frames_num == number_of_simulation_new_frames:
            temporary_history_len = len(self.history)
            for pop_frame_num in range(temporary_history_len - self.history_len):
                self.history.pop(0)
            frames_to_return = self.history[-number_of_frames:]
        else:
            frames_to_return = []

        return frames_to_return

    def _compare_camera_state_to_base_state(self, camera_state: CameraState) -> bool:   #TODO
        return True
