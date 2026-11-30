import torch
import os
from model.st_gcn_model.model import StGcnModel
from model.st_gcn_model.postprocessor import Postprocessor
from model.st_gcn_model.preprocessor import Preprocessor


class StgcnPoseSequencesProcessor:

    def __init__(self, config, sequence_normalizer):
        self.model = StGcnModel(config)
        self.preprocessor = Preprocessor(sequence_normalizer)
        self.postprocessor = Postprocessor()
        self.dev = "cuda:0"
        model_dir = os.path.join(config.models_weights_dir, config.save_model_name)
        load_model_path = os.path.join(model_dir, f'epoch{config.load_model_epoch}.pth')
        self._load_weights(load_model_path)

    def _load_weights(self, model_weights_path):
        checkpoint = torch.load(model_weights_path)
        self.model.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.model.eval()
        self.model.model.to(self.dev)
        del checkpoint

    def process_sequence(self, sequence):
        return self.postprocessor(self.model.extract_feature(self.preprocessor(sequence)))



