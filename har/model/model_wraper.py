from typing import Callable

from model.processor import BaseProcessor


class ModelWrapper:
    def __init__(self, model: Callable,
                 preprocessor: BaseProcessor = BaseProcessor(),
                 postprocessor: BaseProcessor = BaseProcessor()):
        self.model = model
        self.preprocessing_pipeline = preprocessor
        self.postprocessing_pipeline = postprocessor

    def inference_step(self, image):
        prepared_image = self.preprocessing_pipeline(image)
        model_output = self.model(prepared_image)
        return self.postprocessing_pipeline(model_output)