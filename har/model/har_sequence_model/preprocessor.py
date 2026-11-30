import torch
from model.processor import BaseProcessor


class Preprocessor(BaseProcessor):
    def __init__(self, skeleton_sequence_normalizer):
        self.skeleton_sequence_normalizer = skeleton_sequence_normalizer
        self.dev = "cuda:0"

    def __call__(self, data):
        return self._preprocess_sequences(data)

    def _preprocess_sequences(self, data):
        rescaled_skeleton_sequence = self._rescale_sequences(data)
        rescaled_skeleton_sequence = self._cut_out_confeidence_channel(rescaled_skeleton_sequence)
        rescaled_skeleton_sequence = rescaled_skeleton_sequence.transpose(3, 0, 2, 1)
        rescaled_skeleton_sequence = torch.from_numpy(rescaled_skeleton_sequence)
        rescaled_skeleton_sequence = rescaled_skeleton_sequence.unsqueeze(0)
        return rescaled_skeleton_sequence.float().to(self.dev).detach()

    def _rescale_sequences(self, data):
        print('RESCALLING SEQUENCE')
        data = self.skeleton_sequence_normalizer.normalize_sequence(data)
        return data

    def _cut_out_confeidence_channel(self, data):
        return data[..., :2]
