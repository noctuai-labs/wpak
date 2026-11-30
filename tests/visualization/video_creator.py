import cv2
import os


class VideoCreator:

    def __init__(self, width, height, save_video_path):
        self.video = cv2.VideoWriter(save_video_path, cv2.VideoWriter_fourcc(*'mp4v'), 60, (width, height))

    def update_videos(self, frame):
        self.video.write(frame)

    def release_video(self):
        self.video.release()
