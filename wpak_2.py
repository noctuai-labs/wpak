from data_structures.wpak_dataclasses import (WPAK2Input, WPAK2RunResults, DangerousIncidentObject,
                                              SpecificModelProcessorInput, AnomalySuspectObject, TimeStamp)
from typing import List, Type, Dict, TypeVar
from specific_models_processors.base_specific_model_processor import BaseSpecificModelProcessor

SpecificModelProcessor = TypeVar('SpecificModelProcessor', bound=BaseSpecificModelProcessor)


class WPAK_2:

    def __init__(self, specific_models_processors_dict: Dict[str, SpecificModelProcessor]):
        self.specific_models_processors_dict = specific_models_processors_dict

    def run(self, wpak_2_input: WPAK2Input) -> WPAK2RunResults:
        all_dangerous_incident_objects = []
        anomaly_suspect_objects = wpak_2_input.anomaly_suspect_objects
        time_stamp = wpak_2_input.time_stamp

        ## Overwrite WPAK2 results with WPAK1 to be able to use it in transform_wpak_results_to_dataset_predictions.py

        # import numpy as np
        # all_dangerous_incident_objects = [DangerousIncidentObject(
        #     yolo_ann=obj.yolo_ann,
        #     specific_model_processor_name='WPAK1_passed_to_WPAK2_Results',
        #     probabilities=np.array([obj.anomality])
        # ) for obj in wpak_2_input.anomaly_suspect_objects]
        # wpak_2_run_results = WPAK2RunResults(dangerous_incident_objects=all_dangerous_incident_objects,
        #                                      time_stamp=wpak_2_input.time_stamp)
        ####

        for model_processor_name, specific_model_processor in self.specific_models_processors_dict.items():
            specific_model_processor_input = self._get_specific_model_processor_input(model_processor_name,
                                                                                      anomaly_suspect_objects,
                                                                                      time_stamp)
            dangerous_incident_objects = specific_model_processor.run(specific_model_processor_input)
            all_dangerous_incident_objects.extend(dangerous_incident_objects)

        all_dangerous_incident_objects = self._integrate_dangerous_event_objects(all_dangerous_incident_objects)
        wpak_2_run_results = WPAK2RunResults(dangerous_incident_objects=all_dangerous_incident_objects,
                                             time_stamp=wpak_2_input.time_stamp)
        return wpak_2_run_results

    def _integrate_dangerous_event_objects(self, dangerous_event_objects: List[DangerousIncidentObject])\
            -> List[DangerousIncidentObject]:  #TODO some dangerous event objects may have the same location, decide what to do with that (maybe at this point do nothing, we will have just HAR and Fire ans Smoke)
        return dangerous_event_objects

    @staticmethod
    def _get_specific_model_processor_input(model_processor_name: str,
                                            anomaly_suspect_objects: List[AnomalySuspectObject], time_stamp: TimeStamp)\
            -> SpecificModelProcessorInput:
        specific_model_processor_input = SpecificModelProcessorInput(time_stamp=time_stamp, model_inputs=[],
                                                                     filtered_detector_output=[])
        for anomaly_suspect_object in anomaly_suspect_objects:
            specific_model_input = getattr(anomaly_suspect_object.specific_models_inputs, model_processor_name)
            if specific_model_input:
                yolo_ann = anomaly_suspect_object.yolo_ann
                specific_model_processor_input.model_inputs.append(specific_model_input)
                specific_model_processor_input.filtered_detector_output.append(yolo_ann)
        return specific_model_processor_input
