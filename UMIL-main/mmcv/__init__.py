"""Small MMCV compatibility shim for the UMIL data pipeline.

The original project depends on old ``mmcv-full``. On newer GPUs, the matching
PyTorch/MMCV binary stack is no longer practical, and this repository only uses
lightweight MMCV helpers. This module implements the subset UMIL imports.
"""

import json
import os
import pickle

import cv2
import numpy as np
import yaml


def is_str(value):
    return isinstance(value, str)


def is_tuple_of(value, expected_type):
    return isinstance(value, tuple) and all(isinstance(item, expected_type) for item in value)


def load(path):
    ext = os.path.splitext(path)[1].lower()
    mode = "rb" if ext in (".pkl", ".pickle") else "r"
    with open(path, mode) as handle:
        if ext in (".pkl", ".pickle"):
            return pickle.load(handle)
        if ext == ".json":
            return json.load(handle)
        if ext in (".yaml", ".yml"):
            return yaml.safe_load(handle)
    raise ValueError("Unsupported file extension for mmcv.load: {}".format(path))


def dump(obj, path):
    ext = os.path.splitext(path)[1].lower()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    mode = "wb" if ext in (".pkl", ".pickle") else "w"
    with open(path, mode) as handle:
        if ext in (".pkl", ".pickle"):
            pickle.dump(obj, handle)
            return
        if ext == ".json":
            json.dump(obj, handle)
            return
        if ext in (".yaml", ".yml"):
            yaml.safe_dump(obj, handle)
            return
    raise ValueError("Unsupported file extension for mmcv.dump: {}".format(path))


def use_backend(_backend):
    return None


def _interpolation_flag(interpolation):
    mapping = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "area": cv2.INTER_AREA,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    return mapping.get(interpolation, cv2.INTER_LINEAR)


def imresize(img, size, interpolation="bilinear"):
    width, height = size
    return cv2.resize(img, (int(width), int(height)), interpolation=_interpolation_flag(interpolation))


def imflip_(img, direction="horizontal"):
    if direction == "horizontal":
        img[...] = np.flip(img, axis=1)
    elif direction == "vertical":
        img[...] = np.flip(img, axis=0)
    else:
        raise ValueError("Unsupported flip direction: {}".format(direction))
    return img


def iminvert(img):
    return 255 - img


def imnormalize_(img, mean, std, to_bgr=False):
    if to_bgr and img.ndim == 3 and img.shape[2] == 3:
        img[...] = img[..., ::-1]
    img -= mean
    img /= std
    return img


def imfrombytes(content, flag="color", channel_order="bgr"):
    img_np = np.frombuffer(content, np.uint8)
    if flag == "grayscale":
        return cv2.imdecode(img_np, cv2.IMREAD_GRAYSCALE)
    img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
    if img is None:
        return None
    if channel_order == "rgb":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def rescale_size(old_size, scale):
    width, height = old_size
    if isinstance(scale, (float, int)):
        scale_factor = float(scale)
    else:
        max_long_edge = max(scale)
        max_short_edge = min(scale)
        long_edge = max(height, width)
        short_edge = min(height, width)
        scale_factor = min(max_long_edge / long_edge, max_short_edge / short_edge)
    new_width = max(int(round(width * scale_factor)), 1)
    new_height = max(int(round(height * scale_factor)), 1)
    return new_width, new_height
