# from typing import Callable
#
#
# class BaseProcessor:
#     def __init__(self, callable_pipeline: Callable = lambda x: x):
#         self.callable_pipeline = callable_pipeline
#
#     def __call__(self, to_process):
#         return self.callable_pipeline(to_process)

from typing import Callable

from abc import ABC, abstractmethod

class BaseProcessor(ABC):
    @abstractmethod
    def __call__(self, data_to_process):
        pass