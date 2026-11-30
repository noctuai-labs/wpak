import yaml
import os
from dotmap import DotMap
from root import ROOT_DIR


def get_config(relative_config_path: str = None):
    if relative_config_path:
        config = DotMap(yaml.load(open(os.path.join(ROOT_DIR, relative_config_path)), Loader=yaml.FullLoader))
    else:
        config = DotMap(yaml.load(open(os.path.join(ROOT_DIR, 'configs/config.yaml')), Loader=yaml.FullLoader))
    return config


def get_model_processor_config(processor_name: str, relative_config_path: str = None):
    if relative_config_path:
        config = DotMap(yaml.load(open(os.path.join(ROOT_DIR, relative_config_path)), Loader=yaml.FullLoader))
    else:
        config = DotMap(yaml.load(open(os.path.join(ROOT_DIR, f'configs/{processor_name}_config.yaml')),
                                  Loader=yaml.FullLoader))
    config.processor_name = processor_name
    return config
