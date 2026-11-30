from model.processor import BaseProcessor
import torch
import numpy as np

from root import DEVICE
from yolov5.utils.datasets import letterbox


class YoloPreprocessor(BaseProcessor):
    def __init__(self, input_image_width: int):
        self.input_width = input_image_width

    def __call__(self, image):
        img = letterbox(image, new_shape=self.input_width)[0]

        # Convert
        img = img.transpose(2, 0, 1)
        img = np.ascontiguousarray(img)

        img = torch.from_numpy(img).to(DEVICE)
        img = img.float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)
        return img


# if __name__ == '__main__':
#     import cv2
#     import numpy as np

#     p = Preprocessor(300, 300)
#     img = cv2.imread('/home/lukasz/Obrazy/000035.jpg')
#     img = p(img)
#     img = img.cpu().numpy()[0, ...]
#     img = np.transpose(img, [1, 2, 0])
#     print(img.shape)
#     cv2.imshow('aa', img)
#     _ = cv2.waitKey(1000)
