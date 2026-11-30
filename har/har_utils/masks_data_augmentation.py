import numpy as np
import pickle
import random
import seaborn as sns
import matplotlib.pyplot as plt
import os

RESULTS_SAVE_DIR = '/home/michal/Documents/New_Semantive_Tasks/har_pipeline_results/dataset_analyzis_plots'

ORIGINAL_POSES_FILE_PATH = '/home/michal/Documents/Datasets/HARMCSemantiveOffice/new_poses_dir/SemantiveOfficeMC5ClassesTrain.npy'
ORIGINAL_POSES_LABELS_FILE_PATH = '/home/michal/Documents/Datasets/HARMCSemantiveOffice/new_poses_dir/SemantiveOfficeMC5ClassesTrain_labels.pkl'
AUGMENTED_DATA_SAVE_DIR = '/home/michal/Documents/Datasets/HARMCSemantiveOffice/new_poses_dir/'
DATASET_NAME = 'SemantiveOfficeMC5ClassesTrain'
ACTIONS_NAMES = {0: 'chodzenie', 1: 'pajacyki', 2: 'przysiady', 3: 'stanie', 4: 'upadek'}
ACTION_LABELS = [0, 1, 2, 3, 4]
MASKS_IMPOSING_PROBABILITY_MATRIX = np.array([[0.5, 0.1, 0.1, 0.1, 0.2],
                                              [0.1, 0.5, 0.1, 0.1, 0.2],
                                              [0.1, 0.1, 0.5, 0.1, 0.2],
                                              [0.1, 0.1, 0.1, 0.5, 0.2],
                                              [0.1, 0.1, 0.1, 0.1, 0.6]])
DATA_LENGTH_AUGMENTATION_MULTIPLICATION_FACTOR = 2  #int, if 2 the augmented train_data_batch is 2 times as long as original, ...


class SkeletonDataAugmentation:

    def __init__(self):
        self._load_original_files()
        self._get_class_numbers()

    def _load_original_files(self):
        self.original_poses = np.load(ORIGINAL_POSES_FILE_PATH)
        with open(ORIGINAL_POSES_LABELS_FILE_PATH, 'rb') as f:
            self.original_sample_names, self.original_labels = pickle.load(f)

    def _get_class_numbers(self):
        self.class_numbers = {}
        for action_num in ACTIONS_NAMES:
            self.class_numbers[action_num] = [num for num, label in enumerate(self.original_labels)
                                              if label == action_num]

    def create_augmented_data(self):
        masked_poses, masked_data_sample_names, masked_data_labels = self._create_masked_data()
        augmented_labels = self.original_labels + masked_data_labels
        augmented_sample_names = self.original_sample_names + masked_data_sample_names
        augmented_data = np.concatenate((self.original_poses, masked_poses), axis=0)
        self._save_data(augmented_data, augmented_sample_names, augmented_labels)

    def _save_data(self, augmented_data, augmented_sample_names, augmented_labels):
        labels_file = open(os.path.join(AUGMENTED_DATA_SAVE_DIR, f'augmented_{DATASET_NAME}_labels.pkl'), 'wb')
        pickle.dump([augmented_sample_names, augmented_labels], labels_file)
        np.save(os.path.join(AUGMENTED_DATA_SAVE_DIR, f'augmented_{DATASET_NAME}.npy'), augmented_data)

    def _create_masked_data(self):
        masked_poses, masked_data_sample_names, masked_data_labels = [], [], []
        for sequence_num in range(len(self.original_poses)):
            masks = self._get_masks_for_pose(sequence_num)
            for mask in masks:
                masked_poses.append(self.original_poses[sequence_num] * mask)
                masked_data_sample_names.append(self.original_sample_names[sequence_num])
                masked_data_labels.append(self.original_labels[sequence_num])
        return np.array(masked_poses), masked_data_sample_names, masked_data_labels

    def _get_masks_for_pose(self, pose_num):
        pose_label = self.original_labels[pose_num]
        augmentation_mask_labels = random.choices(population=ACTION_LABELS,
                                                  weights=MASKS_IMPOSING_PROBABILITY_MATRIX[pose_label],
                                                  k=DATA_LENGTH_AUGMENTATION_MULTIPLICATION_FACTOR - 1)
        masks = []
        for mask_label in augmentation_mask_labels:
            mask_pose_num = random.choice(self.class_numbers[mask_label])
            mask = np.zeros_like(self.original_poses[mask_pose_num, 2, :, :, :])
            mask[np.nonzero(self.original_poses[mask_pose_num, 2, :, :, :])] = 1.
            masks.append(mask)
        return masks


if __name__ == '__main__':
    skeleton_data_augmentation = SkeletonDataAugmentation()
    skeleton_data_augmentation.create_augmented_data()
