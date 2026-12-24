from enum import StrEnum

import torch


class DeviceType(StrEnum):
    AUTO = "auto"
    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"


DEVICE: torch.device


def resolve_device(device_type: DeviceType = DeviceType.CPU) -> torch.device:
    match device_type:
        case DeviceType.AUTO:
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")

        case DeviceType.CUDA:
            if not torch.cuda.is_available():
                raise ValueError("CUDA device requested, but CUDA is not available.")
            return torch.device("cuda")

        case DeviceType.MPS:
            if not torch.mps.is_available():
                raise ValueError("MPS device requested, but MPS is not available.")
            return torch.device("mps")

        case DeviceType.CPU:
            return torch.device("cpu")


def init_settings(device_type: DeviceType = DeviceType.CPU) -> None:
    global DEVICE
    DEVICE = resolve_device(device_type)
