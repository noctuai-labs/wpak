from dataclasses import dataclass
from typing import List
from typing_extensions import TypeAlias


@dataclass
class ObjYoloAnn:
    class_id: int
    xc: float
    yc: float
    h: float
    w: float
    conf: float


@dataclass
class ObjAnomalyResult:
    yolo_ann: ObjYoloAnn
    anomality: float  # [0, inf]


FrameAnomalyResult: TypeAlias = List[ObjAnomalyResult]
VideoAnomalyResult: TypeAlias = List[FrameAnomalyResult]


@dataclass
class MultiVideoInferenceResult:
    video_names: List[str]
    per_video_predictions: List[VideoAnomalyResult]  # one VideoAnomalyResult per video_name


@dataclass
class ModelInferenceResult:
    model_name: str
    model_description: str  # Any additional information, can be blank ''
    anomaly_thresholds: List[float]  # List of thresholds, for out of the box evaluation
    inference_predictions_per_video: MultiVideoInferenceResult

@dataclass
class DatasetPredictions:
    dataset_name: str
    dataset_description: str  # Any additional information, can be blank ''
    model_inference_result: ModelInferenceResult