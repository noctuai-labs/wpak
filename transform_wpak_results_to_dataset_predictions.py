import os
from data_structures.wpak_dataclasses import WPAKInferenceResult
from dataclasses import dataclass
from typing import List, Dict
from typing_extensions import TypeAlias
import _pickle as cPickle
import numpy as np
from utils.utils import get_config


WPAK_INFERENCE_RESULTS_DIR = '/home/michal/Downloads/FireAndSmokeWPAKOutputs'
MODEL_NAME = 'wpak__har_inference'
# DATASET_NAME = '1.7_neutral_mix_humans'
DATASET_NAME = 'har_anomaly'
DATASET_PREDICTIONS_DIR = '/home/michal/Downloads/har_model_epoch_60_dataset_predictions/'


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


VideoName = str
MultiVideoInferenceResult = Dict[VideoName, VideoAnomalyResult]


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


def load_dataclass_object(pkl_file_path):
    with open(pkl_file_path, 'rb') as file:
        dataclass_object = cPickle.load(file)
    return dataclass_object


def save_dataclass_object(pkl_file_path, dataclass_object):
    with open(pkl_file_path, 'wb') as output_file:
        cPickle.dump(dataclass_object, output_file)


def transform_wpak_results_to_dataset_predictions(wpak_results: WPAKInferenceResult):

    config = get_config()
    video_anomaly_result = [[] for i in range(config.frame_provider.history_len - 1)]   # empty results for frames without wpak output (by construction of wpak)

    wpak_2_results = wpak_results.wpak_2_results
    for wpak_2_result in wpak_2_results:
        frame_anomaly_result = []
        dangerous_incident_objects = wpak_2_result.dangerous_incident_objects
        for dangerous_incident_object in dangerous_incident_objects:
            # if dangerous_incident_object.specific_model_processor_name == 'fire_and_smoke_specific_model_processor':    #condition to have fire only anomalies
            yolo_ann = dangerous_incident_object.yolo_ann
            yolo_ann.conf = float(yolo_ann.conf)
            yolo_ann.class_id = int(yolo_ann.class_id)
            probabilities = dangerous_incident_object.probabilities
            object_anomaly_result = ObjAnomalyResult(yolo_ann=yolo_ann, anomality=float(np.max(probabilities)))
            frame_anomaly_result.append(object_anomaly_result)
        video_anomaly_result.append(frame_anomaly_result)

    return video_anomaly_result


if __name__ == "__main__":
    multi_video_inference_result = {}
    for wpak_results_file_pkl_name in os.listdir(WPAK_INFERENCE_RESULTS_DIR):
        wpak_results_file_pkl_path = os.path.join(WPAK_INFERENCE_RESULTS_DIR, wpak_results_file_pkl_name)
        video_name = wpak_results_file_pkl_name[:-4]
        wpak_results = load_dataclass_object(wpak_results_file_pkl_path)
        wpak_version_name = wpak_results.wpak_version_name
        video_anomaly_result = transform_wpak_results_to_dataset_predictions(wpak_results)
        multi_video_inference_result[video_name] = video_anomaly_result
    model_inference_result = ModelInferenceResult(model_name=MODEL_NAME, model_description='',
                                                  anomaly_thresholds=[0.0],
                                                  inference_predictions_per_video=multi_video_inference_result)
    dataset_predictions = DatasetPredictions(dataset_name=DATASET_NAME,
                                             dataset_description='',
                                             model_inference_result=model_inference_result)

    save_dataclass_object(pkl_file_path=os.path.join(DATASET_PREDICTIONS_DIR, f'{DATASET_NAME}.pkl'),
                          dataclass_object=dataset_predictions)
