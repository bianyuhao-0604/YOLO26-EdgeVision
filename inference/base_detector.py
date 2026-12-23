from typing import Protocol, runtime_checkable


@runtime_checkable
class Detector(Protocol):

    def infer(self, image):
        ...
