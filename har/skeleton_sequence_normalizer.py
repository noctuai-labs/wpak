import numpy as np


class SkeletonSequenceNormalizer:

    def __init__(self):
        pass

    @staticmethod
    def normalize_sequence(skeleton_sequence: np.ndarray) -> np.ndarray:
        for skeleton_num in range(np.shape(skeleton_sequence)[1]):
            if np.shape(skeleton_sequence[:, skeleton_num, :, 0][skeleton_sequence[:, skeleton_num, :, 2] != 0])[0] > 0:
                min_x = np.amin(skeleton_sequence[:, skeleton_num, :, 0][skeleton_sequence[:, skeleton_num, :, 2] != 0])
                max_x = np.amax(skeleton_sequence[:, skeleton_num, :, 0][skeleton_sequence[:, skeleton_num, :, 2] != 0])
                min_y = np.amin(skeleton_sequence[:, skeleton_num, :, 1][skeleton_sequence[:, skeleton_num, :, 2] != 0])
                max_y = np.amax(skeleton_sequence[:, skeleton_num, :, 1][skeleton_sequence[:, skeleton_num, :, 2] != 0])
                skeleton_sequence[:, skeleton_num, :, 0] -= min_x
                skeleton_sequence[:, skeleton_num, :, 0] /= max(max_x - min_x, 0.00001)
                skeleton_sequence[:, skeleton_num, :, 0] -= 0.5
                skeleton_sequence[:, skeleton_num, :, 1] -= min_y
                skeleton_sequence[:, skeleton_num, :, 1] /= max(max_y - min_y, 0.00001)
                skeleton_sequence[:, skeleton_num, :, 1] -= 0.5
                skeleton_sequence[:, skeleton_num, :, 0][skeleton_sequence[:, skeleton_num, :, 2] == 0] = 0
                skeleton_sequence[:, skeleton_num, :, 1][skeleton_sequence[:, skeleton_num, :, 2] == 0] = 0
        return skeleton_sequence
