import os
import torch

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device('cuda')


def get_absolute_path(relative_path: str):
    return os.path.join(ROOT_DIR, relative_path)
