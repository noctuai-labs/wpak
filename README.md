# WPAK pipeline

## Basic information
This repository contains the WPAK pipeline. Its data classes are defined in
`utils/wpak_dataclasses.py`. The `run` function in `run.py` takes a video stream
and returns a `WPAKInferenceResult`. For multiple cameras, use
`run_multiple_cameras` in `run_multiple_cameras.py`.
`transform_wpak_results_to_dataset_predictions.py` converts pipeline results
to `DatasetPredictions`.
The purpose of this procedure is the possibility to compute the anomaly metrics required in first stage of NCBiR project in the unified way.



!!!

***Anomaly detection based on appearance embedding and clustering returns different values than origin from research model repository for more info refer to above confluence link (with WPAK description)***

!!!

The pipeline, given the single stream simulation or camera, performs the wpak evaluation. The results of both, the first
and the second stage of wpak stream analysis are saved for further investigation (e.g. various metrics calculation).

## How to add a new model (either anomaly or specific one) to the pipeline

Technically, to add a new model to the WPAK pipeline, either the anomaly or specific one, the following steps have to
be done:

- Create ModelProcessor class
- Create associated configuration file
- Modification of *run.py* to take into account the new model processor
- Update of general configuration file (only for new anomaly model)
- Update of SpecificModelInputs dataclass in *./utils/wpak_dataclasses.py* (only for new specific model)
- Update of relevant methods in WPAK, WPAK_1 and WPAK_2 classes

### Details

#### Create ModelProcessor class for anomaly model
To add a new anomaly model to the pipeline, the new anomaly model processor class has to be defined. It should be a child
class to BaseAnomalyModelProcessor (see **./anomaly_models_processors/base_anomaly_model_processor.py**).
In particular the class has to contain the implementation of the method *run* which
takes as an input either the *DetectorBasedAnomalyModelProcessorInput* or *WholeFrameBasedAnomalyModelProcessorInput*
object and outputs list of *AnomalySuspectObject* objects (see **./utils/wpak_dataclasses.py** for definitions of dataclasses).
If necessary, the list of types allowed for *AnomalyModelInput* dataclass to assume can be extended.
Each anomaly model processor should create the required (for the particular model) types of specific_model_inputs - a part of each
*AnomalySuspectObject* object. The anomaly model processor class name should end with AnomalyModelProcessor.

#### Create ModelProcessor class for specific model
To add a new specific model to the pipeline, the new specific model processor class has to be defined. It should be a child
class of BaseSpecificModelProcessor (see **./specific_models_processors/base_specific_model_processor.py**).
In particular the class has to contain the implementation of the method *run* which
takes as an input either the Image or a tensor depending on the model type. The method should output the list of
*DangerousIncidentObject* objects (see **./utils/wpak_dataclasses.py** for definitions of dataclasses). If necessary, the
list of types allowed for the *run* method input can be extended. The specific model processor class name should end
with SpecificModelProcessor.

#### Create associated configuration file
The convention imposed in this repository is to keep all the parameters of the particular model processor in the
configuration file with the relative path **./configs/{model_processor_name}_config.yaml**, where the
*model_processor_name* is the snake_case version of corresponding class name. The configuration
dictionary (DotMap) should be the only argument of the model processor initialization.

#### Modification of *run.py* to take into account the new model processor
The modification has 3 small steps:

- Creation of configuration dictionary (DotMap), for example:
```
fire_and_smoke_anomaly_model_processor_config =\
        get_model_processor_config(processor_name='fire_and_smoke_anomaly_model_processor')
```
the function *get_model_processor_config* loads the configuration dictionary and automatically adds the *processor_name* field.
- Creation of ModelProcessorClass object, for example:
```
fire_and_smoke_anomaly_model_processor =\
        FireAndSmokeAnomalyModelProcessor(config=fire_and_smoke_anomaly_model_processor_config)
```
- Extending the proper dictionary of model processors (i.e. one of *detector_based_anomaly_models_processors*, 
*whole_frame_based_anomaly_models_processors* and *specific_models_processors*) with the key-value pair, where the key
is the snake_case version of corresponding model processor class name and the value is the created ModelProcessor class
object.

#### Update of general configuration file (only for new anomaly model)
For a new anomaly model, in the general configuration file the dictionary **wpak.anomaly_thresholds**,
where the anomaly thresholds for anomaly models above which the anomalous object should be analyzed are defined,
should be extended.


#### Update of SpecificModelInputs dataclass in *./utils/wpak_dataclasses.py* (only for new specific model)

For a new specific model the SpecificModelInputs dataclass in *./utils/wpak_dataclasses.py* should be extended with the
field in which the input for this model can be stored. The name of the field should be the name of the specific
ModelProcessor class (in snake_case version). Moreover, also the relevant anomaly models should be extended accordingly,
i.e. the specific model input should be created in the anomaly model processors, which outputs anomaly objects that
should be analyzed by the added specific model.

#### Update of relevant methods in WPAK, WPAK_1 and WPAK_2 classes for a new anomaly model
While adding a new anomaly model, the private methods of class WPAK_1:
- *_get_whole_frame_based_anomaly_model_processor_input*
- *_filter_detector_output*
- *_get_anomaly_model_input*
- *_integrate_anomaly_suspect_objects*

should be extended to create proper input for the new anomaly model processor and to take into account only the part of
the output of the detector which is relevant for this anomaly model processor. The *model_processor_name* in the
argument of those functions is the new of the ModelProcessor dataclass written in snake_case.

#### Update of relevant methods in WPAK, WPAK_1 and WPAK_2 classes for a new specific model

While adding a new specific model, the methods of class WPAK:
- *create_wpak_2_input_after_zoom*
- *get_anomaly_object_to_zoom_if_recommended*
- *decide_if_remain_zoomed*
- *filter_anomaly_suspect_objects*
as well as the private method of class WPAK_2:
- *_integrate_dangerous_event_objects*
should be extended according to the properties of added specific model.

## How to get set up

### Prerequisites
For smooth experience, you should have those installed:

Nvidia Driver 460 or higher.
Docker Nvidia / gpu support.

### Set up
Docker GPU
The recommended way to run this repository is inside a docker container.

To build and run default GPU image you can simply run:

```bash
sudo docker build -t wpak_env .
sudo docker run -it --gpus all --rm -v $PWD/:/workspace -v directory_with_data/:/workspace/data wpak_env
```

## Model weights

The source release contains the pipeline code. Supply the weights for your
selected TRT Pose, ST-GCN and YOLOv5 models in the paths referenced by the
configuration before running inference.

## License

The project code is available for research and commercial use under the [GNU Affero General Public License version 3 only](LICENSE) (`AGPL-3.0-only`). We also offer a separate Enterprise license for use of our code on proprietary terms. Third-party components retain their respective licenses.
