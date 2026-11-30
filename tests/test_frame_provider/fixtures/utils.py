import random
from PIL import Image

import numpy as np
import cv2
import os
from root import ROOT_DIR


def create_images_list(width=1280, height=720, channel=3, number_of_frames=10):
    images = []
    for frame_count in range(number_of_frames):
        if random.random() < 0.5:
            img = 255 * np.ones((height, width, channel), dtype=np.uint8)
        else:
            img = np.zeros((height, width, channel), dtype=np.uint8)
        images.append(Image.fromarray(img))
    return images


def create_video_with_random_frames_and_get_its_path_and_images(video_file_name, width=1280, height=720, channel=3,
                                                                fps=30, number_of_frames=10):

    video_path = os.path.join(ROOT_DIR, f'tests/data/{video_file_name}.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(video_path, fourcc, float(fps),
                            (width, height))

    images = create_images_list(width, height, channel, number_of_frames)
    for image in images:
        video.write(np.array(image))

    video.release()
    return video_path, images
