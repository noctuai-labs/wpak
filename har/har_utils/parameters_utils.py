import yaml
import os
from dotmap import DotMap
from root import ROOT_DIR


# SHARED_MAIN_PARAMETERS_CONFIG_NAME = 'config_shared_main_parameters.yaml'
# SPECIFIC_CONFIGS_FILES_NAMES = {
#     'Yolov5ImageProcessor': 'config_yolov5.yaml',
#     'TrtposeImageProcessor': 'config_trt_pose.yaml',
#     'MosaicCreator': 'config_mosaic_creator.yaml',
#     'SinglePoseTracker': 'config_single_pose_tracker.yaml',
#     'MultiPoseTracker': 'config_multi_pose_tracker.yaml',
#     'TrainPosesDataCreator': 'config_data_creator.yaml',
#     'HarTrainer': 'config_har_trainer.yaml',
#     'VideoHarAnalyzer': 'config_video_har_analyzer.yaml',
#     'GwapStGcnModel': 'config_har_model.yaml',
#     'StGcnModel': 'config_har_model.yaml',
#     'SequenceDataAugmentation': 'config_sequence_data_augmentation.yaml',
# }
# LISTS_OF_SHARED_PARAMETERS_IN_SPECIFIC_CONFIGS_FILES_NAMES = {
#     'Yolov5ImageProcessor': [],
#     'TrtposeImageProcessor': [],
#     'MosaicCreator': [],
#     'SinglePoseTracker': [],
#     'MultiPoseTracker': ['model_sequence_length'],
#     'TrainPosesDataCreator': [],
#     'HarTrainer': ['classes_labels', 'dataset_sequence_length', 'model_sequence_length', 'load_model_epoch',
#                    'model_comment', 'add_beg_zeros_prob', 'models_weights_dir', 'train_test_results_dir',
#                    'train_data_path', 'test_data_path', 'speedup_augmentation', 'cover_augmentation_prob',
#                    'soft_labels_smoothing'],
#     'VideoHarAnalyzer': ['classes_labels', 'model_comment', 'model_sequence_length', 'make_speedup_augmentation',
#                          'add_beg_zeros_prob', 'model_sequence_length',
#                          'load_model_epoch', 'minimal_category_confidence', 'anomalous_actions_numbers'],
#     'StGcnModel': ['classes_labels', 'load_model_epoch', 'models_weights_dir'],
#     'GwapStGcnModel': ['classes_labels', 'load_model_epoch', 'models_weights_dir'],
#     'SequenceDataAugmentation': ['classes_labels', 'make_speedup_augmentation', 'model_sequence_length',
#                                  'dataset_sequence_length', 'add_beg_zeros_prob', 'cover_augmentation_prob',
#                                  'mask_augmentation_prob'],
# }


# def get_shared_parameters_config():
#     return DotMap(yaml.load(open(os.path.join(CONFIGS_DIR, SHARED_MAIN_PARAMETERS_CONFIG_NAME)),
#                             Loader=yaml.FullLoader))


def get_config():
    config = DotMap(yaml.load(open(os.path.join(ROOT_DIR, 'configs/local_config.yaml')),
                              Loader=yaml.FullLoader))
    return config


def get_model_experiment_name(config):
    prefix_dict = {'model_type': '', 'model_comment': '', 'model_sequence_length': 'seq_len_',
                   'add_beg_zeros_prob': 'beg_zeros_prob_',
                   'make_speedup_augmentation': 'speedup_augm_', 'cover_augmentation_prob': 'cover_augm_prob_',
                   'mask_augmentation_prob': 'mask_augm_prob_', 'soft_labels_smoothing': 'soft_l_smoothing_'}
    model_name = ''
    for name_param in config.model_experiment_name_parameters:
        model_name += f'{prefix_dict[name_param]}{config.model_experiment_name_parameters[name_param]}_'
    model_name = model_name[:-1]
    return model_name


def get_analyze_experiment_name(config):
    prefix_dict = {'analyze_mode': '', 'analyze_comment': ''}
    experiment_name = ''
    for name_param in config.analyze_experiment_name_parameters:
        experiment_name += f'{prefix_dict[name_param]}{config.analyze_experiment_name_parameters[name_param]}_'
    experiment_name = experiment_name[:-1]
    return experiment_name
