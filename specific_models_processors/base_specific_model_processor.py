from data_structures.wpak_dataclasses import DangerousIncidentObject, SpecificModelProcessorInput
from typing import List


class BaseSpecificModelProcessor:

    def __init__(self, config):
        self.processor_name = config.processor_name  #can be 'har', 'fire_and_smoke', ''
        self.config = config
        ...

    def run(self, input: SpecificModelProcessorInput) -> List[DangerousIncidentObject]:
        ...
