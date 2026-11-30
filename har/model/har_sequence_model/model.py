from har.model.base_model import BaseModel
from har.har_sequence_models import gwap_stgcn
from har.har_sequence_models import st_gcn
import numpy as np


class HarSequenceModel(BaseModel):
    
    def __init__(self, model_type, in_channels, num_classes, graph_args, edge_importance_weighting):
        if model_type == 'st_gcn':
            self.model = st_gcn.Model(in_channels, num_classes, graph_args, edge_importance_weighting)
        elif model_type == 'gwap_st_gcn':
            self.model = gwap_stgcn.HARSTGCNModel(in_channels, num_classes, graph_args, edge_importance_weighting)

    def __call__(self, data):
        return self.model(data)

    def extract_feature(self, data):
        # print(np.shape(data))
        return self.model.extract_feature(data)
