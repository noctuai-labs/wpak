import torch
from dataclasses import dataclass
from typing import List, Union
from datetime import datetime
from PIL.Image import Image
import numpy as np
from typing_extensions import TypeAlias


@dataclass
class TimeStamp:
    datetime: datetime = None
    frame_number: int = None


@dataclass
class CapturedFrame:
    image: Image
    time_stamp: TimeStamp


@dataclass
class ObjYoloAnn:
    class_id: int
    xc: float
    yc: float
    h: float
    w: float
    conf: float


AnomalyModelInput: TypeAlias = Union[Image, List[Image]]


@dataclass
class DetectorBasedAnomalyModelProcessorInput:
    time_stamp: TimeStamp
    model_inputs: List[AnomalyModelInput]
    filtered_detector_output: List[ObjYoloAnn]


@dataclass
class WholeFrameBasedAnomalyModelProcessorInput:
    time_stamp: TimeStamp
    model_input: AnomalyModelInput


@dataclass
class HarSpecificModelInput:
    single_skeleton_sequence: np.ndarray
    trace_index: int


@dataclass
class SpecificModelsInputs:
    har_specific_model_processor: HarSpecificModelInput = None
    fire_and_smoke_specific_model_processor: Image = None


@dataclass
class SpecificModelProcessorInput:
    time_stamp: TimeStamp
    model_inputs: List[Union[HarSpecificModelInput, Image]]
    filtered_detector_output: List[ObjYoloAnn]


@dataclass
class AnomalySuspectObject:
    yolo_ann: ObjYoloAnn
    anomaly_model_processor_name: str
    anomality: float  # [0, 1] #should be normalized in a way, that its value can be (approximately) interpreted as probability of anomaly; it means that output of the models should be rescaled and calibrated on chosen validation set
    specific_models_inputs: SpecificModelsInputs


@dataclass
class WPAK1RunResults:
    anomaly_suspect_objects: List[AnomalySuspectObject]
    time_stamp: TimeStamp


WPAK2Input: TypeAlias = WPAK1RunResults


@dataclass
class DangerousIncidentObject:
    yolo_ann: ObjYoloAnn
    specific_model_processor_name: str
    probabilities: np.ndarray  # multi-class or multi-label classes probabilities


@dataclass
class WPAK2RunResults:
    dangerous_incident_objects: List[DangerousIncidentObject]
    time_stamp: TimeStamp


@dataclass
class WPAKInferenceResult:
    wpak_version_name: str
    simulation_name: str
    wpak_version_description: str  # Any additional information, can be blank ''
    simulation_description: str  # Any additional information, can be blank ''
    wpak_1_results: List[WPAK1RunResults]
    wpak_2_results: List[WPAK2RunResults]


@dataclass
class CameraState:  #TODO
    xyz: float
