from anomaly.anomaly_output import AnomalyOutput
from image_pose_visualizer import ImagePoseVisualizer
from video_creator import VideoCreator
from loaders.opencv_video_loader import OpencvVideoLoader
from loaders.opencv_image_loader import OpencvImageLoader
import torch
import cv2
import os


MOVIES_DIR_PATH = '/home/michal/Documents/Datasets/anomalie/ExemplaryDataset/Anomaly/Appearance/Human/CAM_02/videos'
PKL_MULTI_VIDEO_INFERENCE_RESULT_PATH = '/home/michal/Documents/Research/har/research-har-pipeline/results/gwap_st_gcn_real_data_seq_len_80_beg_zeros_prob_0.8_speedup_augm_True_cover_augm_prob_0.4_mask_augm_prob_0.4_soft_l_smoothing_0.0/no_modification_/dataset_predictions.pkl'
OUTPUT_DIR = '/home/michal/Documents/Datasets/har/Paczka_A/test_videos'


def test_anomaly_output():
    anomaly_output = AnomalyOutput()
    anomaly_output.load_dataset_predictions(PKL_MULTI_VIDEO_INFERENCE_RESULT_PATH)
    for video_file_name in os.listdir(MOVIES_DIR_PATH):
        video_path = os.path.join(MOVIES_DIR_PATH, video_file_name)
        vcap = cv2.VideoCapture(video_path)  # 0=camera
        video_width, video_height = int(vcap.get(3)), int(vcap.get(4))

        created_video_path = os.path.join(OUTPUT_DIR, f'video_{video_file_name}')

        video_creator = VideoCreator(video_width, video_height, created_video_path)
        image_pose_visualizer = ImagePoseVisualizer(action_minimal_confidence=0.3)

        if os.path.isdir(video_path):
            video_loader = OpencvImageLoader(video_path)
        else:
            video_loader = OpencvVideoLoader(video_path)

        for frame_num, img in enumerate(video_loader.generate_loads()):
            detector_output = get_detector_output(anomaly_output, video_file_name, frame_num)
            image = image_pose_visualizer.get_image_with_skeletons_bounding_boxes_and_har_labels(img, skeletons=[],
                                                                                                 intensity=[],
                                                                                                 detector_output=detector_output,
                                                                                                 person_action_labels=[],
                                                                                                 person_action_confidences=[])
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            video_creator.update_videos(image)
        video_creator.release_video()
        break


def get_detector_output(anomaly_output, video_file_name, frame_num):
    bounding_boxes_results_fir_visualization = []
    multi_video_inference_result = anomaly_output.multi_video_inference_result
    video_inference_result = multi_video_inference_result[video_file_name[:-4]]
    frame_anomaly_result = video_inference_result[frame_num]
    for object_anomaly_result in frame_anomaly_result:
        yolo_ann = object_anomaly_result.yolo_ann
        x1 = int(yolo_ann.xc - yolo_ann.w / 2)
        x2 = int(yolo_ann.xc + yolo_ann.w / 2)
        y1 = int(yolo_ann.yc - yolo_ann.h / 2)
        y2 = int(yolo_ann.yc + yolo_ann.h / 2)
        box = torch.tensor([x1, y1, x2, y2, 1., 1.], dtype=int)
        bounding_boxes_results_fir_visualization.append(box)
        print(box)
    return bounding_boxes_results_fir_visualization


if __name__ == '__main__':
    test_anomaly_output()
