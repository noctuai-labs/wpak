import torch
import json
from trt_pose import coco
from trt_pose.parse_objects import ParseObjects
from typing import Tuple, Union


class Postprocessor:

    def __init__(self):
        with open('har/trt-pose/human_pose.json', 'r') as f:
            human_pose = json.load(f)

        topology = coco.coco_category_to_topology(human_pose)
        self.parse_objects = ParseObjects(topology)

    def __call__(self, model_output: Tuple[Union[torch.FloatTensor, torch.cuda.FloatTensor],
                                           Union[torch.FloatTensor, torch.cuda.FloatTensor]]):
        cmap, paf = model_output
        cmap, paf = cmap.detach().cpu(), paf.detach().cpu()
        counts, objects, peaks, confidences = self.parse_objects(cmap, paf)  # , cmap_threshold=0.1, link_threshold=0.1)
        return counts, objects, peaks, confidences
