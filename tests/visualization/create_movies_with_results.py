import os
import cv2 as cv
from typing import List
from data_structures.wpak_dataclasses import WPAKInferenceResult, WPAK1RunResults, WPAK2RunResults
import _pickle as cPickle
from tests.visualization.image_results_visualizer import ImageResultsVisualizer
from tests.visualization.video_creator import VideoCreator


# WPAK_INFERENCE_RESULT_FILE_PATH = '/home/michal/Downloads/NCBR_Fire1h_3Cams/aggregated_beginning_of_s1p4c3.pkl'
WPAK_INFERENCE_RESULT_FILE_PATH = '/home/michal/Downloads/NCBR_Fire1h_3Cams/aggregated_beginning_of_LS_Main_2..FinalImage.pkl'
# MOVIE_FILE_PATH = '/home/michal/Documents/Datasets/anomalie/Anomalie_Ludzie-Agresja/CAM_05/Walka_cam05_v001_FinalImage.0000.mp4'
# MOVIE_FILE_PATH = '/home/michal/Downloads/Fire_and_Smoke_Part/Bright-Humans/No-Precipitation-Light/Cam1203-h400/Videos/Anomaly_Appearance_Fire-and-Smoke_Bright-Humans_No-Precipitation-Light_Cam1203-h400_0001.mp4'
# MOVIE_FILE_PATH = '/home/michal/Downloads/Fire_and_Smoke_Part/Bright-Humans/No-Precipitation-Light/Cam1203-h400/Videos/Anomaly_Appearance_Fire-and-Smoke_Bright-Humans_No-Precipitation-Light_Cam1203-h400_0002.mp4'
# MOVIE_FILE_PATH = '/home/michal/Downloads/MovieRenders/Anomaly/Motion/Human/Bright-Humans/Fight/1on1/No-Precipitation-Light/Cam2232_h266/Videos/Anomaly_Motion_Human_Bright-Humans_Fight_1on1_No-Precipitation-Light_Cam2232_h266_0003.mp4'
# MOVIE_FILE_PATH = '/home/michal/Downloads/NCBR_Fire1h_3Cams/beginning_of_s1p4c3.mp4'
MOVIE_FILE_PATH = '/home/michal/Downloads/NCBR_Fire1h_3Cams/beginning_of_LS_Main_2..FinalImage.mp4'
# MOVIE_FILE_PATH = '/home/michal/Documents/Datasets/fire_and_smoke/nature_videos/fire/posVideo10.869.avi'
OUTPUT_DIR = '/home/michal/Documents/Research/wpak_and_anomalies/wpak/tests/data/wpak_results'
SPECIFIC_MODELS_PROCESSORS_OUTPUTS_DICT = {'har_specific_model_processor': {'classes_labels': {0: 'falling',
                                                                                               1: 'fighting',
                                                                                               2: 'running',
                                                                                               3: 'standing',
                                                                                               4: 'walking'},
                                                                            'output_type': 'multi_class'},
                                           'fire_and_smoke_specific_model_processor': {'classes_labels': {0: 'fire',
                                                                                                          1: 'smoke'},
                                                                                       'output_type': 'multi_label'}}
ANOMALY_MODELS_PROCESSORS_OUTPUTS_DICT = {'har_anomaly_model_processor': {'output_name': 'har anomality'},
                                          'fire_and_smoke_anomaly_model_processor': {'output_name': 'fire/smoke anomality'}}


def create_movie_with_final_results(wpak_2_results: List[WPAK2RunResults], movie_file_path: str, output_dir: str,
                                    image_visualizer: ImageResultsVisualizer):
    stream = cv.VideoCapture(movie_file_path)
    video_width, video_height = int(stream.get(3)), int(stream.get(4))
    video_name = os.path.split(movie_file_path)[-1]
    output_video_path = os.path.join(output_dir, f'aggregated_specific_results_of_{video_name}')
    video_creator = VideoCreator(width=video_width, height=video_height, save_video_path=output_video_path)

    ret, frame = stream.read()
    video_frame_number = 0
    while ret and len(wpak_2_results) > 0:
        wpak_2_result = wpak_2_results.pop(0)
        while len(wpak_2_results) > 0 and wpak_2_result.time_stamp.frame_number > video_frame_number:
            ret, frame = stream.read()
            video_frame_number += 1
            video_creator.update_videos(frame)
        if wpak_2_result.time_stamp.frame_number == video_frame_number:
            dangerous_incident_objects = wpak_2_result.dangerous_incident_objects
            yolo_anns = []
            specific_model_processor_names = []
            probabilities_list = []
            for dangerous_incident_object in dangerous_incident_objects:
                yolo_anns.append(dangerous_incident_object.yolo_ann)
                specific_model_processor_names.append(dangerous_incident_object.specific_model_processor_name)
                probabilities_list.append(dangerous_incident_object.probabilities)
            frame = image_visualizer.get_image_with_bounding_boxes_and_specific_labels(frame, yolo_anns,
                                                                                       specific_model_processor_names,
                                                                                       probabilities_list)

        video_creator.update_videos(frame)
        ret, frame = stream.read()
        video_frame_number += 1
    video_creator.release_video()


def create_movie_with_anomaly_results(wpak_1_results: List[WPAK1RunResults], movie_file_path: str, output_dir: str,
                                        image_visualizer: ImageResultsVisualizer):
    stream = cv.VideoCapture(movie_file_path)
    video_width, video_height = int(stream.get(3)), int(stream.get(4))
    video_name = os.path.split(movie_file_path)[-1]
    output_video_path = os.path.join(output_dir, f'aggregated_anomaly_results_of_{video_name}')
    video_creator = VideoCreator(width=video_width, height=video_height, save_video_path=output_video_path)

    ret, frame = stream.read()
    video_frame_number = 0
    while ret and len(wpak_1_results) > 0:
        wpak_1_result = wpak_1_results.pop(0)
        while len(wpak_1_results) > 0 and wpak_1_result.time_stamp.frame_number > video_frame_number:
            ret, frame = stream.read()
            video_frame_number += 1
            video_creator.update_videos(frame)
        if wpak_1_result.time_stamp.frame_number == video_frame_number:
            anomaly_suspect_objects = wpak_1_result.anomaly_suspect_objects
            yolo_anns = []
            anomaly_model_processor_names = []
            anomalities_list = []
            for anomaly_suspect_object in anomaly_suspect_objects:
                yolo_anns.append(anomaly_suspect_object.yolo_ann)
                anomaly_model_processor_names.append(anomaly_suspect_object.anomaly_model_processor_name)
                anomalities_list.append(anomaly_suspect_object.anomality)
            frame = image_visualizer.get_image_with_bounding_boxes_and_anomaly_labels(frame, yolo_anns,
                                                                                       anomaly_model_processor_names,
                                                                                       anomalities_list)

        video_creator.update_videos(frame)
        ret, frame = stream.read()
        video_frame_number += 1
    video_creator.release_video()


if __name__ == "__main__":

    image_results_visualizer = ImageResultsVisualizer(SPECIFIC_MODELS_PROCESSORS_OUTPUTS_DICT,
                                                      ANOMALY_MODELS_PROCESSORS_OUTPUTS_DICT)

    wpak_inference_result = cPickle.load(open(WPAK_INFERENCE_RESULT_FILE_PATH, 'rb'))
    wpak_1_results = wpak_inference_result.wpak_1_results
    wpak_2_results = wpak_inference_result.wpak_2_results
    create_movie_with_anomaly_results(wpak_1_results, MOVIE_FILE_PATH, OUTPUT_DIR, image_results_visualizer)
    create_movie_with_final_results(wpak_2_results, MOVIE_FILE_PATH, OUTPUT_DIR, image_results_visualizer)
