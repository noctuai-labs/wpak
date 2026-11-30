from typing import Callable
import json

import torch
from trt_pose.models.resnet import resnet18_baseline_att
from model.base_model import BaseModel


class TrtPose(BaseModel):
    def __init__(self, weights_path):
        with open('har/trt-pose/human_pose.json', 'r') as f:
            human_pose = json.load(f)

        num_parts = len(human_pose['keypoints'])
        num_links = len(human_pose['skeleton'])
        model = resnet18_baseline_att(num_parts, 2 * num_links).cuda().eval()
        print(f'loading trt-pose weights from checkpoint {weights_path}')

        model.load_state_dict(torch.load(weights_path)['model_state_dict'])
        # checkpoint = torch.load(weights_path)
        # model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))

        self.model = model

    def __call__(self, image):
        return self.model(image)
