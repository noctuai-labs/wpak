from model.processor import BaseProcessor


class Postprocessor(BaseProcessor):
    def __init__(self):
        pass

    def __call__(self, model_output):
        return model_output


