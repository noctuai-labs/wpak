from typing import Tuple
from torchvision import transforms


def parse_target_size(input_shape: str) -> Tuple[int, int]:
    """Converts "target-size" string to Tuple of integers."""
    split = tuple(input_shape.split(','))
    assert len(split) == 2, "Input shape must be two values, comma separated."
    height, width = split
    return int(height), int(width)


def get_frame_transform(target_size):
    target_size = parse_target_size(target_size)
    frame_transform = transforms.Compose(
                [
                    transforms.Resize(target_size),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )
    return frame_transform
