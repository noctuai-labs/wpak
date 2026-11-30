import torch
import os
import numpy as np
from har.model.har_sequence_model.model import HarSequenceModel
from har.model.har_sequence_model.postprocessor import Postprocessor
from har.model.har_sequence_model.preprocessor import Preprocessor
from har.skeleton_sequence_normalizer import SkeletonSequenceNormalizer
from typing import Dict, Union, Tuple
from root import DEVICE


class HarPoseSequencesProcessor:

    def __init__(self, sequence_normalizer: SkeletonSequenceNormalizer, model_type: str, har_sequence_model_path: str,
                 in_channels: int, num_classes: int, graph_args: Dict, edge_importance_weighting: bool):
        self.model = HarSequenceModel(model_type, in_channels, num_classes, graph_args, edge_importance_weighting)
        self.preprocessor = Preprocessor(sequence_normalizer)
        self.postprocessor = Postprocessor()
        self._load_weights(har_sequence_model_path)
        self.model.model.to(DEVICE)
        self.model.model.eval()

    def _load_weights(self, model_weights_path: str):
        checkpoint = torch.load(model_weights_path)
        self.model.model.load_state_dict(checkpoint['model_state_dict'])
        # self.model.model.load_state_dict(checkpoint.get('model_state_dict', checkpoint), strict=False)
        del checkpoint

    def process_sequence(self, sequence: np.ndarray) -> Tuple[Union[torch.FloatTensor, torch.cuda.FloatTensor],
                                                              Union[torch.FloatTensor, torch.cuda.FloatTensor]]:
        return self.postprocessor(self.model.extract_feature(self.preprocessor(sequence)))
