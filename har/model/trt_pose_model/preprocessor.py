import numpy as np
import torchvision.transforms as transforms
import PIL.Image
import torch
import cv2

COCO_MEAN = torch.Tensor([0.485, 0.456, 0.406]).cuda()
COCO_STD = torch.Tensor([0.229, 0.224, 0.225]).cuda()


class Preprocessor:

    def __init__(self):
        self.input_height = 224
        self.input_width = 224

    def __call__(self, image: np.ndarray):
        image = cv2.resize(image, (self.input_width, self.input_height))
        image = PIL.Image.fromarray(image)
        image = transforms.functional.to_tensor(image).to(torch.device('cuda'))
        image.sub_(COCO_MEAN[:, None, None]).div_(COCO_STD[:, None, None])
        return image[None, ...]