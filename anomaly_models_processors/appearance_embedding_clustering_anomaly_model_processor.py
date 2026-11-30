import _pickle
from typing import List

import numpy as np
import torch
from PIL.Image import Image
from dotmap import DotMap
from sklearn.cluster import KMeans
from sklearn.preprocessing import Normalizer
from torch import nn
from torchvision.transforms import transforms

from anomaly_models_processors.base_anomaly_model_processor import BaseAnomalyModelProcessor
from appearance_embedding_clustering.embedder_factory import EmbeddingModelFactory
from appearance_embedding_clustering.transforms import IMAGENET_TRANSFORM
from data_structures.wpak_dataclasses import DetectorBasedAnomalyModelProcessorInput, AnomalySuspectObject, \
    SpecificModelsInputs
from root import DEVICE


class AppearanceEmbeddingCLusteringModelProcessor(BaseAnomalyModelProcessor):
    def __init__(self, config: DotMap):
        super().__init__(config)
        self.device = DEVICE
        self.img_transform_pipeline: transforms.Compose = IMAGENET_TRANSFORM
        self.embedding_normalizer: Normalizer = Normalizer(norm='l2')

        self.embedding_model: nn.Module = EmbeddingModelFactory.get('mobilenetv2')  # output shape [1, 1280]
        self.clusterer: KMeans = KMeans(n_clusters=1)  # only clusterer is trained
        self.load(
            embedding_model_weights_torch_pt_path=config.embedding_model_weights_torch_pt_path,
            clustering_model_sklearn_kmeans_pkl_path=config.clustering_model_sklearn_kmeans_pkl_path,
        )
        self.embedding_model.to(self.device)
        self.embedding_model.eval()

    def run(self, input: DetectorBasedAnomalyModelProcessorInput) -> List[AnomalySuspectObject]:

        anomaly_suspect_object_list: List[AnomalySuspectObject] = []
        for obj_image, obj_yolo_ann in zip(input.model_inputs, input.filtered_detector_output):
            anomality_score = self._predict_on_img(obj_image)

            anomaly_suspect_object = AnomalySuspectObject(
                yolo_ann=obj_yolo_ann,
                anomaly_model_processor_name=self.processor_name,
                anomality=anomality_score,
                specific_models_inputs=SpecificModelsInputs(),
            )
            anomaly_suspect_object_list.append(anomaly_suspect_object)
        return anomaly_suspect_object_list

    def load(self, embedding_model_weights_torch_pt_path: str, clustering_model_sklearn_kmeans_pkl_path: str):
        self.embedding_model = torch.load(embedding_model_weights_torch_pt_path)

        with open(clustering_model_sklearn_kmeans_pkl_path, "rb") as input_file:
            self.clusterer: KMeans = _pickle.load(input_file)

    def _predict_on_img(self, image: Image) -> float:
        '''Predicts distance to the closest cluster'''
        image_embedding_normalized = self._create_normalized_embedding_on_img(image)
        return self._predict_on_normalized_embedding(image_embedding_normalized)

    def _predict_on_normalized_embedding(self,
                                         image_embedding_normalized: np.ndarray) \
            -> float:  # input shape [1, 1280] mobilenetv2
        clusters_distances = self.clusterer.transform(image_embedding_normalized)
        return np.min(clusters_distances).item()

    def _create_normalized_embedding_on_img(self,
                                            image: Image) -> np.ndarray:  # output shape [1, 1280] mobilenetv2
        preprocessed_img = self.img_transform_pipeline(image)
        model_input = torch.unsqueeze(preprocessed_img, 0)
        model_input = model_input.to(self.device)

        with torch.no_grad():
            image_embedding = self.embedding_model(model_input)

        image_embedding = image_embedding.detach().cpu().numpy()
        normalized_image_embedding = self.embedding_normalizer.transform(image_embedding)

        return normalized_image_embedding
