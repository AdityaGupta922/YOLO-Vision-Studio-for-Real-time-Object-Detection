"""
Centralized model loading with Streamlit caching.
Models are loaded once and reused across reruns.
"""

import torch
import streamlit as st
from typing import Union, Optional, List
from ultralytics import YOLO, YOLOWorld, YOLOE

import config
# Removed yolov4_service import for cleaner PPE-focused code


@st.cache_resource
def load_model(model_name: str) -> YOLO:
    """Load a YOLO / RT-DETR model (detection / segmentation / pose).

    Checks the local ``weights/`` directory first; falls back to
    ultralytics auto-download, then sweeps stray weights into ``weights/``.
    """
    path = config.resolve_model_path(model_name)
    model = YOLO(path)
    config.sweep_stray_weights()
    return model


@st.cache_resource
def load_world_model(model_name: str) -> YOLOWorld:
    """Load a YOLO World v2 model for open-vocabulary detection.

    Uses the ``YOLOWorld`` class which supports natural language
    text prompts like "person in black", "red car", etc.
    """
    path = config.resolve_model_path(model_name)
    model = YOLOWorld(path)
    config.sweep_stray_weights()
    return model


@st.cache_resource
def load_yoloe_model(model_name: str) -> YOLOE:
    """Load a YOLOE model for text-prompted detection + segmentation.

    Uses the ``YOLOE`` class which supports category-level text prompts
    and produces both bounding boxes and instance segmentation masks.
    """
    path = config.resolve_model_path(model_name)
    model = YOLOE(path)
    config.sweep_stray_weights()
    return model


def _ensure_device(model) -> None:
    """Move model to the best available device.

    This fixes the "index is on cpu, different from cuda:0" error
    that occurs when ``set_classes()`` creates CPU tensors while the
    model weights live on CUDA.
    """
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    try:
        # Move the inner nn.Module (catches buffers + non-parameter tensors)
        if hasattr(model, "model") and hasattr(model.model, "to"):
            model.model.to(device)
        model.to(device)
    except Exception:
        pass


def _set_world_classes(model: YOLOWorld, classes: List[str]) -> None:
    """Safely set classes on a YOLOWorld model, avoiding CPU/CUDA mismatch.

    ``set_classes()`` internally creates text-embedding tensors on CPU.
    If the model is already on CUDA (e.g. after a prior ``predict()``),
    calling ``set_classes()`` directly causes a device mismatch crash.

    Fix: move model → CPU → set_classes → move to **best** device.
    We always move to the best available device (CUDA if present) after
    setting classes, because freshly loaded models start on CPU and
    ``predict()`` alone may not move the text-embedding tensors.
    """
    # 1. CPU so set_classes creates embeddings on the same device as weights
    model.to("cpu")
    model.set_classes(classes)

    # 2. Move everything (weights + fresh text embeddings) to best device
    best = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(best)


def _set_yoloe_classes(model: YOLOE, classes: List[str]) -> None:
    """Safely set classes on a YOLOE model, avoiding CPU/CUDA mismatch.

    Same pattern as ``_set_world_classes`` but for YOLOE.
    YOLOE supports category-level labels (not descriptive phrases).
    """
    model.to("cpu")
    model.set_classes(classes)
    best = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(best)


def get_model_for_task(
    task: str,
    world_classes: Optional[List[str]] = None,
    model_name: Optional[str] = None,
) -> Union[YOLO, YOLOWorld, None]:
    """Return the appropriate model for *task*.

    Parameters
    ----------
    task : str
        One of the ``config.TASKS_LIST`` values.
    world_classes : Optional[List[str]]
        Required when *task* is ``config.TASK_WORLD``.
    model_name : Optional[str]
        Specific model filename chosen by the user via sidebar.
        Falls back to the default for the task if ``None``.
    """
    # Simplified for PPE-only functionality
    name = model_name or config.PPE_MODEL

    try:
        # Simplified for PPE-only functionality
        # PPE models are regular YOLO models, trained on PPE detection classes
        return load_model(name)
    except Exception as exc:
        st.error(f"❌ Failed to load model for **{task}**: {exc}")
        return None


def load_fresh_model(
    task: str,
    world_classes: Optional[List[str]] = None,
    model_name: Optional[str] = None,
) -> Union[YOLO, YOLOWorld]:
    """Load a **fresh** (uncached) model instance.

    Used by multi-video mode so each video gets isolated tracking
    state (ByteTrack / BoTSORT state lives on the model).
    """
    # Simplified for PPE-only functionality
    name = model_name or config.PPE_MODEL
    path = config.resolve_model_path(name)

    m = YOLO(path)
    config.sweep_stray_weights()
    return m
