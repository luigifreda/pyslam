"""
* This file is part of PYSLAM
* Adpated from adapted from https://github.com/lzx551402/contextdesc/blob/master/utils/tf.py, see the license therein.
* Copyright (C) 2016-present Luigi Freda <luigi dot freda at gmail dot com>
*
* PYSLAM is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* PYSLAM is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with PYSLAM. If not, see <http://www.gnu.org/licenses/>.
"""

import os
import torch
import numpy as np


# Convert to numpy
def to_np(x, ret_type=float) -> np.ndarray:
    x_np: np.ndarray = None
    if type(x) == torch.Tensor:
        x_np = x.detach().cpu().numpy()
    else:
        x_np = np.array(x)
    x_np = x_np.astype(ret_type)
    return x_np


def to_device(batch, device, callback=None, non_blocking=False):
    """Transfer some variables to another device (i.e. GPU, CPU:torch, CPU:numpy).

    batch: list, tuple, dict of tensors or other things
    device: pytorch device or 'numpy'
    callback: function that would be called on every sub-elements.
    """
    if callback:
        batch = callback(batch)

    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}

    if isinstance(batch, (tuple, list)):
        return type(batch)(to_device(x, device) for x in batch)

    x = batch
    if device == "numpy":
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
    elif x is not None:
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        if torch.is_tensor(x):
            x = x.to(device, non_blocking=non_blocking)
    return x


def to_numpy(x):
    return to_device(x, "numpy")


def to_cpu(x):
    return to_device(x, "cpu")


def to_cuda(x):
    return to_device(x, "cuda")


def safe_empty_cache() -> None:
    """Aggressively free CUDA/CPU memory."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def invert_se3(T: torch.Tensor) -> torch.Tensor:
    """Invert batched SE3 matrices."""
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    t_inv = -(Rt @ t.unsqueeze(-1)).squeeze(-1)
    Tin = torch.eye(4, device=T.device, dtype=T.dtype).expand(T.shape)
    Tin = Tin.clone()
    Tin[..., :3, :3] = Rt
    Tin[..., :3, 3] = t_inv
    return Tin


# Precision modes of a model run (see resolve_inference_precision)
kInferencePrecisions = ("amp", "fp32", "bf16", "fp16")


def resolve_inference_precision(precision: str, device) -> tuple:
    """
    (weights dtype, autocast dtype or None) of a precision mode on a device:
      amp:  fp32 weights, autocast in bf16 (CUDA compute capability >= 8, else fp16); parts of a
            model that disable autocast run in fp32. On CPU: plain fp32.
      fp32: fp32 weights, no autocast.
      bf16, fp16: weights and inputs cast to that dtype, no autocast: the whole model runs in half
            precision, including the parts that disable autocast. About half the weight memory and
            the activation memory of amp, at a cost in numerical precision.
    bf16 needs compute capability >= 8 on CUDA; fp16 needs CUDA.
    """
    if precision not in kInferencePrecisions:
        raise ValueError(f"precision must be one of {kInferencePrecisions}, got {precision!r}")
    device = torch.device(device)
    is_cuda = device.type == "cuda"
    major = torch.cuda.get_device_capability(device)[0] if is_cuda else None
    if precision == "fp32" or (precision == "amp" and not is_cuda):
        return torch.float32, None
    if precision == "amp":
        return torch.float32, torch.bfloat16 if major >= 8 else torch.float16
    if precision == "bf16":
        if is_cuda and major < 8:
            raise ValueError(
                f"bf16 needs CUDA compute capability >= 8 (this GPU: {major}.x): use fp16 or amp"
            )
        return torch.bfloat16, None
    if not is_cuda:
        raise ValueError("fp16 needs CUDA: use bf16 or fp32 on CPU")
    return torch.float16, None


def floating_tensors_to(data, dtype=torch.float32):
    """Recursively cast the floating-point tensors of a (nested) dict/list/tuple to dtype."""
    if isinstance(data, torch.Tensor):
        return data.to(dtype) if data.is_floating_point() and data.dtype != dtype else data
    if isinstance(data, dict):
        return {k: floating_tensors_to(v, dtype) for k, v in data.items()}
    if isinstance(data, list):
        return [floating_tensors_to(v, dtype) for v in data]
    if isinstance(data, tuple):
        return tuple(floating_tensors_to(v, dtype) for v in data)
    return data


def keep_dtype_of_positional_embeddings(model: torch.nn.Module) -> int:
    """
    VGGT's DPT heads add a positional embedding computed in fp32/fp64 (_apply_pos_embed), which
    promotes half-precision features to fp32 before the next half-precision convolution. Wrap that
    method, on each module of the model that has it, so that its output keeps the dtype of its
    input. Returns the number of modules wrapped. Only for models whose weights are cast to half
    precision (see resolve_inference_precision).
    """
    count = 0
    for module in model.modules():
        apply_pos_embed = getattr(module, "_apply_pos_embed", None)
        if apply_pos_embed is None or getattr(apply_pos_embed, "_keeps_dtype", False):
            continue

        def wrapped(x, *args, _orig=apply_pos_embed, **kwargs):
            return _orig(x, *args, **kwargs).to(x.dtype)

        wrapped._keeps_dtype = True
        module._apply_pos_embed = wrapped
        count += 1
    return count
