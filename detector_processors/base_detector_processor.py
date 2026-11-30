from data_structures.wpak_dataclasses import CapturedFrame, ObjYoloAnn

from typing import List
from dotmap import DotMap


class BaseDetectorProcessor:

    def __init__(self, config: DotMap):
        self.config = config
        ...

    def run(self, input: CapturedFrame, previous_detector_output: List[ObjYoloAnn],
            modify_confidences_with_previous_detections: bool) -> List[ObjYoloAnn]:
        ...
