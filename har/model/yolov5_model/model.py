from model.base_model import BaseModel
from root import DEVICE
from yolov5.models.experimental import attempt_load


class Yolov5(BaseModel):
    def __init__(self, weights_path):
        print(f'loading Yolov5 weights from checkpoint {weights_path}')
        self.model = attempt_load(weights_path, map_location=DEVICE)

    def __call__(self, image):
        return self.model(image, augment=False)[0]