"""
设备选择模块
=============
根据硬件环境自动选择最优计算设备。

选择优先级: NVIDIA CUDA GPU > Apple MPS (Metal) > CPU

典型用法::

    device = get_device()
    tensor = tensor.to(device)
"""

import logging
import torch

__all__ = ["get_device", "get_device_info"]

logger = logging.getLogger(__name__)


def get_device(prefer_gpu: bool = True, prefer_mps: bool = True) -> torch.device:
    """
    根据优先级选择计算设备: GPU > MPS > CPU

    Args:
        prefer_gpu: 是否优先使用 CUDA GPU
        prefer_mps: 是否优先使用 Apple MPS (Metal Performance Shaders)

    Returns:
        torch.device: 选定的设备
    """
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        logger.info(f"✓ 使用 CUDA GPU: {gpu_name} ({gpu_memory:.1f} GB)")
        return device

    if prefer_mps and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("✓ 使用 Apple MPS (Metal Performance Shaders)")
        return device

    device = torch.device("cpu")
    logger.info("✓ 使用 CPU")
    return device


def get_device_info(device: torch.device) -> dict:
    """获取设备详细信息"""
    info = {
        "device_type": str(device),
        "torch_version": torch.__version__,
    }

    if device.type == "cuda":
        info.update({
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_count": torch.cuda.device_count(),
            "gpu_memory_total_gb": round(
                torch.cuda.get_device_properties(0).total_mem / (1024 ** 3), 2
            ),
            "gpu_memory_allocated_gb": round(
                torch.cuda.memory_allocated(0) / (1024 ** 3), 2
            ),
            "cuda_version": torch.version.cuda,
        })
    elif device.type == "mps":
        info["backend"] = "Metal Performance Shaders"

    return info
