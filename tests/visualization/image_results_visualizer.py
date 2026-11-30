import numpy as np
import cv2
from typing import Dict, Union


class ImageResultsVisualizer:

    def __init__(self, specific_models_processors_outputs_dict: Dict[str, Dict[str, Union[str, Dict[int, str]]]],
                 anomaly_models_processors_outputs_dict: Dict[str, Dict[str, str]]):
        self.specific_models_processors_outputs_dict = specific_models_processors_outputs_dict
        self.anomaly_models_processors_outputs_dict = anomaly_models_processors_outputs_dict

    def get_image_with_bounding_boxes_and_specific_labels(self, image, yolo_anns, specific_model_processor_names,
                                                          probabilities_list):
        self._draw_bounding_boxes(image, yolo_anns)
        labels = self._get_specific_labels(specific_model_processor_names, probabilities_list)
        print(labels)
        self._draw_labels(image, yolo_anns, labels)
        return image

    def get_image_with_bounding_boxes_and_anomaly_labels(self, image, yolo_anns, anomaly_model_processor_names,
                                                         anomalities_list):
        self._draw_bounding_boxes(image, yolo_anns)
        labels = self._get_anomaly_labels(anomaly_model_processor_names, anomalities_list)
        print(labels)
        self._draw_labels(image, yolo_anns, labels)
        return image

    def _draw_labels(self, image, yolo_anns, labels):
        image_h, image_w, _ = np.shape(image)
        for object_num, yolo_ann in enumerate(yolo_anns):
            x1 = int((yolo_ann.xc - yolo_ann.w / 2) * image_w)
            x2 = int((yolo_ann.xc + yolo_ann.w / 2) * image_w)
            y1 = int((yolo_ann.yc - yolo_ann.h / 2) * image_h)
            y2 = int((yolo_ann.yc + yolo_ann.h / 2) * image_h)

            pos = (x1, int(max(y1 + 0.1 * (y2-y1), 0)))
            # pos = (int(image_w / 2), int(image_h / 2))
            cv2.putText(image, labels[object_num], pos, cv2.FONT_HERSHEY_TRIPLEX, 1.1, (255, 0, 0))

    def _draw_bounding_boxes(self, image, yolo_anns):
        image_h, image_w, _ = np.shape(image)
        for yolo_ann in yolo_anns:
            x1 = int((yolo_ann.xc - yolo_ann.w / 2) * image_w)
            x2 = int((yolo_ann.xc + yolo_ann.w / 2) * image_w)
            y1 = int((yolo_ann.yc - yolo_ann.h / 2) * image_h)
            y2 = int((yolo_ann.yc + yolo_ann.h / 2) * image_h)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    def _get_specific_labels(self, specific_model_processor_names, probabilities_list):
        labels = []
        for object_num, specific_model_processor_name in enumerate(specific_model_processor_names):
            specific_model_processor_dict = self.specific_models_processors_outputs_dict[specific_model_processor_name]
            probabilities = probabilities_list[object_num]
            label = 'unexpected error'
            probabilities_strings = [f'{probability:.2f}' for probability in probabilities]
            if specific_model_processor_dict['output_type'] == 'multi_label':
                label = ''
                for class_num, class_label in specific_model_processor_dict['classes_labels'].items():
                    label += f'{class_label}: {probabilities[class_num]:.2f}  '
                    # label += f'{class_label}: {probabilities_strings}  '
            elif specific_model_processor_dict['output_type'] == 'multi_class':
                class_num = int(np.argmax(probabilities))
                label = f'{specific_model_processor_dict["classes_labels"][class_num]}: {probabilities[class_num]:.2f}'
                # label = f'{specific_model_processor_dict["classes_labels"][class_num]}: {probabilities_strings}'
            labels.append(label)
        return labels

    def _get_anomaly_labels(self, anomaly_model_processor_names, anomalities_list):
        labels = []
        for object_num, specific_model_processor_name in enumerate(anomaly_model_processor_names):
            anomaly_model_processor_dict = self.anomaly_models_processors_outputs_dict[specific_model_processor_name]
            anomality = anomalities_list[object_num]
            label = 'unexpected error'
            label = f'{anomaly_model_processor_dict["output_name"]}: {anomality:.2f}'
            labels.append(label)
        return labels
