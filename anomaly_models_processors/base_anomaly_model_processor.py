from data_structures.wpak_dataclasses import (DetectorBasedAnomalyModelProcessorInput, AnomalySuspectObject,
                                              WholeFrameBasedAnomalyModelProcessorInput)
from typing import Union, List
from dotmap import DotMap


class BaseAnomalyModelProcessor:

    def __init__(self, config: DotMap):
        self.processor_name = config.processor_name
        self.config = config

    def run(self, input: Union[DetectorBasedAnomalyModelProcessorInput, WholeFrameBasedAnomalyModelProcessorInput])\
            -> List[AnomalySuspectObject]:
        ...
