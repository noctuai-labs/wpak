import _pickle as cPickle
from dataclasses import dataclass
from typing import List
from typing_extensions import TypeAlias
from anomaly.anomaly_dataclasses import DatasetPredictions, ObjAnomalyResult, ObjYoloAnn, ModelInferenceResult


class AnomalyOutput:

    def __init__(self):
        self.multi_video_inference_result = dict()
        self.current_frame_num = -1

    def update_anomaly_output(self, video_name, action_detection_lines, video_width, video_height):
        self.multi_video_inference_result[video_name] =\
            self._create_video_anomaly_result_from_action_detection_lines(action_detection_lines, video_width,
                                                                          video_height)

    def _create_video_anomaly_result_from_action_detection_lines(self, action_detection_lines, video_width,
                                                                 video_height):
        video_anomaly_result = []
        current_frame_anomaly_result = []
        for action_detection_line in action_detection_lines:
            frame_num, x1, y1, x2, y2, tracker_id, action_id, obj_det_conf, act_conf, anomaly_score = action_detection_line.split(' ')
            if float(x2) > 0 and float(y2) > 0:
                x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
                w, h = (x2 - x1) / video_width, (y2 - y1) / video_height
                xc, yc = (x2 + x1) / (2. * video_width), (y2 + y1) / (2. * video_height)
                obj_det_conf = float(obj_det_conf)
                anomaly_score = float(anomaly_score)
                yolo_ann = ObjYoloAnn(class_id=0, xc=xc, yc=yc, h=h, w=w, conf=obj_det_conf)
                object_anomaly_result = ObjAnomalyResult(yolo_ann=yolo_ann, anomality=anomaly_score)
                if frame_num == self.current_frame_num:
                    current_frame_anomaly_result.append(object_anomaly_result)
                else:
                    video_anomaly_result.append(current_frame_anomaly_result)
                    current_frame_anomaly_result = [object_anomaly_result]
                    self.current_frame_num = frame_num
            else:
                video_anomaly_result.append([])
                self.current_frame_num = frame_num
        return video_anomaly_result

    def save_dataset_predictions(self, dataset_predictions_path_pkl: str, model_name: str, model_description: str,
                                    anomaly_thresholds: List[float], dataset_name: str, dataset_description: str):
        model_inference_result = ModelInferenceResult(model_name=model_name, model_description=model_description,
                                                      anomaly_thresholds=anomaly_thresholds,
                                                      inference_predictions_per_video=self.multi_video_inference_result)
        dataset_predictions = DatasetPredictions(dataset_name, dataset_description, model_inference_result)
        with open(dataset_predictions_path_pkl, 'wb') as output_file:
            cPickle.dump(dataset_predictions, output_file)

    def load_dataset_predictions(self, inference_results_path_pkl: str):
        with open(inference_results_path_pkl, 'rb') as file:
            dataset_predictions = cPickle.load(file)
            self.multi_video_inference_result = dataset_predictions.model_inference_result.inference_predictions_per_video
