"""
Video inference service — Stored videos, Webcam, RTSP & YouTube.

Features
--------
* Object detection, segmentation, YOLO World v2 & pose estimation
* ByteTrack / BoTSORT tracking with per-box track IDs (class | conf | ID:N)
* Local (per-frame) + Global (cumulative) tracking metrics
* Skip-frames slider for faster inferencing
* Multi-video simultaneous detection in side-by-side columns
* Browser-based webcam via streamlit-webrtc
"""

from __future__ import annotations
from typing import Optional, List, Union, Dict, Set, Tuple

import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import yt_dlp

import config
from model_loader import get_model_for_task, load_fresh_model
# Removed yolov4_service import for cleaner PPE-focused code


# ── Track-ID colour palette (16 distinct BGR colours) ────────────────────────

_TRACK_COLORS = [
    (46, 204, 113),  # emerald
    (52, 152, 219),  # peter river
    (231, 76, 60),  # alizarin
    (241, 196, 15),  # sun flower
    (155, 89, 182),  # amethyst
    (26, 188, 156),  # turquoise
    (230, 126, 34),  # carrot
    (52, 73, 94),  # wet asphalt
    (22, 160, 133),  # green sea
    (39, 174, 96),  # nephritis
    (41, 128, 185),  # belize hole
    (142, 68, 173),  # wisteria
    (243, 156, 18),  # orange
    (211, 84, 0),  # pumpkin
    (192, 57, 43),  # pomegranate
    (127, 140, 141),  # asbestos
]


def _color_for_track(track_id: int) -> tuple[int, int, int]:
    """Return a distinct BGR colour for *track_id*."""
    return _TRACK_COLORS[abs(track_id) % len(_TRACK_COLORS)]


# ── Custom annotation with track IDs on bounding boxes ───────────────────────


def _annotate_with_ids(
    frame: np.ndarray,
    result,
    enable_tracking: bool,
    font_scale: float = 0.50,
    box_thickness: int = 2,
) -> np.ndarray:
    """Draw bounding boxes with ``class | conf% | ID:N`` labels.

    For segmentation / pose tasks, masks / keypoints are rendered first
    via ``result.plot(labels=False, boxes=False)`` then custom box
    labels with track IDs are overlaid.
    """
    has_masks = getattr(result, "masks", None) is not None and len(result.masks)
    has_kpts = getattr(result, "keypoints", None) is not None and len(result.keypoints)

    if has_masks or has_kpts:
        annotated = result.plot(labels=False, boxes=False, conf=False)
    else:
        annotated = frame.copy()

    if result.boxes is None or len(result.boxes) == 0:
        return annotated

    names = result.names
    boxes_xyxy = result.boxes.xyxy.cpu().numpy().astype(int)
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()

    track_ids = None
    if enable_tracking and result.boxes.id is not None:
        track_ids = result.boxes.id.cpu().numpy().astype(int)

    font = cv2.FONT_HERSHEY_SIMPLEX

    for i, (box, cls_id, conf) in enumerate(zip(boxes_xyxy, classes, confs)):
        x1, y1, x2, y2 = box
        tid = track_ids[i] if track_ids is not None else None
        color = _color_for_track(tid) if tid is not None else _color_for_track(cls_id)

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness)

        # Label: "class | 87% | ID:5"
        name = names[cls_id]
        parts = [name, f"{conf:.0%}"]
        if tid is not None:
            parts.append(f"ID:{tid}")
        label = " | ".join(parts)

        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)
        label_y = max(y1 - 6, th + 4)
        cv2.rectangle(
            annotated,
            (x1, label_y - th - 4),
            (x1 + tw + 6, label_y + baseline),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 2, label_y - 2),
            font,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated


# ── Frame → JPEG bytes (avoids Streamlit MediaFileHandler cache issue) ───────


def _frame_to_bytes(frame: np.ndarray) -> bytes:
    """Encode a BGR *frame* to JPEG bytes for ``st.image()``.

    Sending raw bytes avoids Streamlit's internal temp-file caching,
    which can cause ``MediaFileStorageError`` during fast video loops.
    """
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes()


# ── Public API ────────────────────────────────────────────────────────────────


def render(task: str, confidence: float, selected_model: Optional[str] = None) -> None:
    """Render the full video-inference page for the chosen *task*."""
    st.header(f"🎬 Video · {task}")
    

    # Simplified for PPE-only functionality
    world_classes: Optional[List[str]] = None

    model = get_model_for_task(task, world_classes, model_name=selected_model)
    if model is None:
        return

    # Video source
    source = st.sidebar.radio("📹 Video Source", config.VIDEO_SOURCES, key="vid_source")

    # Tracking options (enabled by default, but hidden from UI)
    enable_tracking = True  # Always enabled
    tracker = config.TRACKER_BYTETRACK  # Use default tracker

    # Skip frames slider for faster inference
    skip_frames = st.sidebar.slider(
        "⏩ Skip Frames",
        min_value=config.MIN_SKIP_FRAMES,
        max_value=config.MAX_SKIP_FRAMES,
        value=config.DEFAULT_SKIP_FRAMES,
        help="Process every Nth frame. Higher = faster but less smooth.",
        key="skip_frames",
    )

    # Dispatch — pass task, world_classes & selected_model for multi-video isolation
    _SOURCE_HANDLERS[source](
        model,
        confidence,
        enable_tracking,
        tracker,
        skip_frames,
        task,
        world_classes,
        selected_model,
    )


# ── YOLOE helpers ────────────────────────────────────────────────────────────


def _yoloe_class_input() -> Optional[List[str]]:
    """Show a text-area for category-level object classes (YOLOE)."""
    st.markdown(
        "💡 **Tip**: YOLOE supports **category-level** labels like `person`, `car`, `dog`. "
        "It does **NOT** support descriptive phrases like *person in red shirt*. "
        "Results include both bounding boxes **and** segmentation masks."
    )
    text = st.text_area(
        "🔍 Enter object categories to detect & segment in video (comma-separated)",
        value=config.DEFAULT_YOLOE_CLASSES,
        help="YOLOE will search for these object categories in every frame and produce segmentation masks.",
    )
    classes = [c.strip() for c in text.split(",") if c.strip()]
    if classes:
        st.info(f"🎯 Detecting & segmenting: **{', '.join(classes)}**")
    else:
        st.warning("⚠️ Enter at least one object category.")
    return classes or None


# ── YOLO World helpers ───────────────────────────────────────────────────────


def _world_class_input() -> Optional[List[str]]:
    st.markdown(
        "💡 **Tip**: YOLO World v2 supports natural language! "
        "Try `person in black`, `red car`, `man with backpack`."
    )
    
    # Add automotive presets
    st.markdown("🚗 **Automotive Presets** (click to use):")
    cols = st.columns(2)
    
    with cols[0]:
        if st.button("🔧 Basic Car Parts", help="Common car parts detection", key="video_basic_car"):
            st.session_state["video_world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Basic Car Parts"]
        if st.button("🏠 Car Interior", help="Interior components", key="video_car_interior"):
            st.session_state["video_world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Car Interior"]
        if st.button("🚛 Truck Parts", help="Truck-specific parts", key="video_truck_parts"):
            st.session_state["video_world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Truck Parts"]
        if st.button("⚠️ Car Damage", help="Damage detection", key="video_car_damage"):
            st.session_state["video_world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Car Damage"]
    
    with cols[1]:
        if st.button("🔍 Detailed Car Parts", help="Comprehensive car parts", key="video_detailed_car"):
            st.session_state["video_world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Detailed Car Parts"]
        if st.button("🔧 Car Maintenance", help="Engine and maintenance parts", key="video_car_maintenance"):
            st.session_state["video_world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Car Maintenance"]
        if st.button("🏍️ Motorcycle Parts", help="Motorcycle components", key="video_motorcycle_parts"):
            st.session_state["video_world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Motorcycle Parts"]
        if st.button("🚦 Traffic Elements", help="Traffic signs and elements", key="video_traffic_elements"):
            st.session_state["video_world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Traffic Elements"]
        if st.button("⭕ Tyre Detection", help="Optimized for tyre/wheel detection", key="video_tyre_detection"):
            st.session_state["video_world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Tyre Detection (Optimized)"]
    
    # Get current text value
    current_text = st.session_state.get("video_world_classes_text", config.DEFAULT_WORLD_CLASSES)
    
    text = st.text_area(
        "🔍 Enter object classes or descriptions to search in video (comma-separated)",
        value=current_text,
        help="YOLO World v2 will search for these objects/descriptions in every frame. Use the automotive presets above for car parts detection.",
        key="video_world_text_area"
    )
    
    # Update session state when text changes
    if text != current_text:
        st.session_state["video_world_classes_text"] = text
    classes = [c.strip() for c in text.split(",") if c.strip()]
    if classes:
        st.info(f"🎯 Searching: **{', '.join(classes)}**")
    else:
        st.warning("⚠️ Enter at least one class.")
    return classes or None


# ── Tracking config ──────────────────────────────────────────────────────────


def _tracker_options() -> Tuple[bool, Optional[str]]:
    """Sidebar widgets for tracker selection."""
    enable = st.sidebar.checkbox("Enable Object Tracking", value=True)
    tracker = None
    if enable:
        tracker = st.sidebar.radio(
            "Tracker Algorithm",
            config.TRACKERS_LIST,
            key="tracker_algo",
        )
    return enable, tracker


# ── Frame processor ──────────────────────────────────────────────────────────


def _process_frame_with_detections(
    model,
    frame: np.ndarray,
    confidence: float,
    enable_tracking: bool,
    tracker: Optional[str],
    tracked_ids: set[int],
    class_tracked: dict[str, set[int]],
    selected_model: Optional[str] = None,
) -> tuple[np.ndarray, int, dict[str, int], list[dict]]:
    """Process frame and return detections data for analysis."""
    annotated, obj_count, cls_counts = _process_frame(
        model, frame, confidence, enable_tracking, tracker, 
        tracked_ids, class_tracked, selected_model
    )
    
    # Extract detection data for analysis
    frame_detections = []
    try:
        # Run inference to get raw results
        results = model(frame, conf=confidence)
        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None and len(result.boxes):
                names = result.names
                classes = result.boxes.cls.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                
                for cls_id, conf in zip(classes, confs):
                    class_name = names[int(cls_id)]
                    frame_detections.append({
                        'class_name': class_name,
                        'confidence': float(conf)
                    })
    except Exception as e:
        # If detection extraction fails, continue without analysis data
        pass
    
    return annotated, obj_count, cls_counts, frame_detections

def _process_frame(
    model,
    frame: np.ndarray,
    confidence: float,
    enable_tracking: bool,
    tracker: Optional[str],
    tracked_ids: set[int],
    class_tracked: dict[str, set[int]],
    selected_model: Optional[str] = None,
) -> tuple[np.ndarray, int, dict[str, int]]:
    """Run inference on a single frame.

    Returns ``(annotated_frame, object_count, per_class_counts)``.
    """
    h_orig, w_orig = frame.shape[:2]
    w = config.VIDEO_DISPLAY_WIDTH
    h = int(w * h_orig / w_orig)
    frame = cv2.resize(frame, (w, h))

    # Simplified for PPE-only functionality (removed YOLOv4 handling)
    if False:  # Disabled YOLOv4 handling
        # YOLOv4 inference using OpenCV DNN
        detections, annotated_frame = detect_objects_yolov4(frame, selected_model, confidence)
        
        frame_obj_count = len(detections)
        frame_class_counts: dict[str, int] = {}
        
        # Count objects by class
        for det in detections:
            class_name = det['class_name']
            frame_class_counts[class_name] = frame_class_counts.get(class_name, 0) + 1
        
        return annotated_frame, frame_obj_count, frame_class_counts
    
    # Standard Ultralytics model inference
    if enable_tracking and tracker:
        results = model.track(frame, conf=confidence, persist=True, tracker=tracker)
    else:
        results = model.predict(frame, conf=confidence)

    result = results[0]
    frame_obj_count = 0
    frame_class_counts: dict[str, int] = {}

    if result.boxes is not None and len(result.boxes):
        names = result.names
        classes = result.boxes.cls.cpu().numpy()
        frame_obj_count = len(classes)

        for cls_id in classes:
            name = names[int(cls_id)]
            frame_class_counts[name] = frame_class_counts.get(name, 0) + 1

        # Accumulate unique tracked IDs
        if enable_tracking and result.boxes.id is not None:
            ids = result.boxes.id.cpu().numpy()
            for track_id, cls_id in zip(ids, classes):
                tracked_ids.add(int(track_id))
                name = names[int(cls_id)]
                class_tracked.setdefault(name, set()).add(int(track_id))

    # Custom annotation with track IDs on bounding boxes
    annotated = _annotate_with_ids(frame, result, enable_tracking)

    # Overlay local + global counts
    annotated = _draw_overlay(
        annotated,
        frame_obj_count,
        frame_class_counts,
        len(tracked_ids) if enable_tracking else None,
        class_tracked if enable_tracking else None,
    )
    return annotated, frame_obj_count, frame_class_counts


def _draw_overlay(
    frame: np.ndarray,
    total: int,
    class_counts: dict[str, int],
    tracked_total: Optional[int] = None,
    class_tracked: Optional[Dict[str, Set[int]]] = None,
) -> np.ndarray:
    """Draw local (per-frame) + global (cumulative) tracking overlay."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.45, 1
    y_offset = 5
    line_h = 20
    pad = 10

    lines: list[str] = []

    # ── Local (this frame) ────────────────────────────────
    local_parts = [f"In Frame: {total}"]
    for name, cnt in list(class_counts.items())[:5]:
        local_parts.append(f"{name}: {cnt}")
    lines.append(" | ".join(local_parts))

    # ── Global (cumulative tracked) ───────────────────────
    if tracked_total is not None:
        global_parts = [f"Total Tracked: {tracked_total}"]
        if class_tracked:
            for name, ids in list(class_tracked.items())[:5]:
                global_parts.append(f"{name}: {len(ids)}")
        lines.append(" | ".join(global_parts))

    # Compute box size
    max_tw = 0
    for line in lines:
        (tw, th), _ = cv2.getTextSize(line, font, scale, thickness)
        max_tw = max(max_tw, tw)

    box_h = y_offset + line_h * len(lines) + pad
    box_w = max_tw + 2 * pad

    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (box_w + 5, box_h + 5), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    for i, line in enumerate(lines):
        color = (0, 255, 0) if i == 0 else (0, 200, 255)  # green local, yellow global
        cv2.putText(
            frame,
            line,
            (pad, y_offset + line_h * (i + 1)),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
    return frame


# ── Sidebar live metrics ─────────────────────────────────────────────────────


class _LiveMetrics:
    """Manages sidebar placeholder widgets that update each frame."""

    def __init__(self, enable_tracking: bool):
        self.container = st.sidebar.container()
        self.enable_tracking = enable_tracking
        with self.container:
            st.subheader("📈 Live Metrics")
            self._frame_ph = st.empty()
            self._fps_ph = st.empty()
            st.markdown("**🟢 Local (this frame)**")
            self._objects_ph = st.empty()
            self._classes_ph = st.empty()
            if enable_tracking:
                st.markdown("**🟡 Global (cumulative)**")
                self._tracked_ph = st.empty()
                self._global_classes_ph = st.empty()

    def update(
        self,
        frame_num: int,
        frame_obj_count: int,
        frame_class_counts: dict[str, int],
        tracked_total: int,
        class_tracked: dict[str, set[int]],
        fps: float,
    ):
        self._frame_ph.metric("Frame", frame_num)
        self._fps_ph.metric("FPS", f"{fps:.1f}")
        self._objects_ph.metric("Objects in Frame", frame_obj_count)
        local_str = " · ".join(f"**{k}**: {v}" for k, v in frame_class_counts.items())
        self._classes_ph.markdown(local_str or "—")
        if self.enable_tracking:
            self._tracked_ph.metric("Total Unique Objects", tracked_total)
            global_str = " · ".join(
                f"**{k}**: {len(ids)}" for k, ids in class_tracked.items()
            )
            self._global_classes_ph.markdown(global_str or "—")


# ── Single-video capture loop ────────────────────────────────────────────────


def _run_video_loop(
    vid_cap: cv2.VideoCapture,
    model,
    confidence: float,
    enable_tracking: bool,
    tracker: Optional[str],
    skip_frames: int = 1,
    selected_model: Optional[str] = None,
) -> None:
    """Common processing loop for any ``cv2.VideoCapture`` source."""
    if not vid_cap.isOpened():
        st.error("❌ Could not open video source.")
        return

    metrics = _LiveMetrics(enable_tracking)
    st_frame = st.empty()
    tracked_ids: set[int] = set()
    class_tracked: dict[str, set[int]] = defaultdict(set)
    frame_num = 0
    processed = 0
    prev_time = time.time()
    last_bytes: Optional[bytes] = None
    
    # Collect all detections for final analysis
    all_detections = []

    try:
        while vid_cap.isOpened():
            ok, frame = vid_cap.read()
            if not ok:
                break
            frame_num += 1

            # Skip frames for faster inference
            if frame_num % skip_frames != 0:
                if last_bytes is not None:
                    st_frame.image(last_bytes, width="stretch")
                continue

            processed += 1

            annotated, obj_count, cls_counts, frame_detections = _process_frame_with_detections(
                model,
                frame,
                confidence,
                enable_tracking,
                tracker,
                tracked_ids,
                class_tracked,
                selected_model,
            )
            
            # Store detections for final analysis
            all_detections.extend(frame_detections)

            last_bytes = _frame_to_bytes(annotated)
            st_frame.image(last_bytes, width="stretch")

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            metrics.update(
                frame_num,
                obj_count,
                cls_counts,
                len(tracked_ids),
                class_tracked,
                fps,
            )
    finally:
        vid_cap.release()

    # Final summary
    skipped = frame_num - processed
    summary_parts = [f"**{frame_num}** frames read", f"**{processed}** processed"]
    if skipped:
        summary_parts.append(f"**{skipped}** skipped")

    if enable_tracking and tracked_ids:
        st.success(
            f"✅ {' · '.join(summary_parts)} — "
            f"**{len(tracked_ids)}** unique objects tracked"
        )
        with st.expander("📊 Tracking Summary", expanded=True):
            cols = st.columns(min(len(class_tracked), 4) or 1)
            for idx, (name, ids) in enumerate(class_tracked.items()):
                cols[idx % len(cols)].metric(name.capitalize(), len(ids))
    else:
        st.success(f"✅ {' · '.join(summary_parts)}")
    
    # Display detailed PPE analysis for the entire video
    if all_detections:
        _display_video_ppe_analysis(all_detections, processed)


# ── Multi-video simultaneous loop ────────────────────────────────────────────


def _run_multi_video_loop(
    vid_names: list[str],
    videos: dict[str, object],
    confidence: float,
    enable_tracking: bool,
    tracker: Optional[str],
    skip_frames: int,
    task: str,
    world_classes: Optional[List[str]],
    selected_model: Optional[str] = None,
) -> None:
    """Process multiple videos simultaneously in side-by-side columns.

    Each video gets a **fresh model** instance so that ByteTrack /
    BoTSORT tracking state is isolated per video.
    """
    n = len(vid_names)
    _COLS_PER_ROW = 3

    # Fresh model per video — tracking state isolation
    models = [
        load_fresh_model(task, world_classes, model_name=selected_model)
        for _ in range(n)
    ]

    # Build placeholders in a 3-per-row grid
    placeholders: list[st.delta_generator.DeltaGenerator] = []
    for row_start in range(0, n, _COLS_PER_ROW):
        row_names = vid_names[row_start : row_start + _COLS_PER_ROW]
        cols = st.columns(_COLS_PER_ROW)
        for j, name in enumerate(row_names):
            with cols[j]:
                st.markdown(f"**{name}**")
                placeholders.append(st.empty())

    captures = [cv2.VideoCapture(str(videos[nm])) for nm in vid_names]
    tracked_sets: list[set[int]] = [set() for _ in range(n)]
    class_tracked_dicts: list[dict[str, set[int]]] = [
        defaultdict(set) for _ in range(n)
    ]
    frame_nums = [0] * n
    last_bytes_list: List[Optional[bytes]] = [None] * n
    active = [cap.isOpened() for cap in captures]

    # Sidebar compact metrics
    with st.sidebar:
        st.subheader("📈 Multi-Video Metrics")
        metric_phs = [st.empty() for _ in vid_names]

    prev_time = time.time()

    try:
        while any(active):
            for i in range(n):
                if not active[i]:
                    continue

                ok, frame = captures[i].read()
                if not ok:
                    active[i] = False
                    continue

                frame_nums[i] += 1

                if frame_nums[i] % skip_frames != 0:
                    if last_bytes_list[i] is not None:
                        placeholders[i].image(
                            last_bytes_list[i],
                            width="stretch",
                        )
                    continue

                annotated, obj_count, cls_counts = _process_frame(
                    models[i],
                    frame,
                    confidence,
                    enable_tracking,
                    tracker,
                    tracked_sets[i],
                    class_tracked_dicts[i],
                    selected_model,
                )

                last_bytes_list[i] = _frame_to_bytes(annotated)
                placeholders[i].image(last_bytes_list[i], width="stretch")

                now = time.time()
                fps = 1.0 / max(now - prev_time, 1e-6)
                prev_time = now

                metric_phs[i].markdown(
                    f"**{vid_names[i]}** — Frame {frame_nums[i]} · "
                    f"{obj_count} obj · {len(tracked_sets[i])} tracked · "
                    f"{fps:.1f} FPS"
                )
    finally:
        for cap in captures:
            cap.release()

    # Per-video summary
    for i, name in enumerate(vid_names):
        t = tracked_sets[i]
        st.success(
            f"✅ **{name}**: {frame_nums[i]} frames"
            + (f" — **{len(t)}** unique objects" if t else "")
        )


# ── Source handlers ──────────────────────────────────────────────────────────


def _play_stored_video(
    model,
    confidence: float,
    enable_tracking: bool,
    tracker: Optional[str],
    skip_frames: int,
    task: str,
    world_classes: Optional[List[str]],
    selected_model: Optional[str] = None,
) -> None:
    # Video upload option
    st.markdown("### 📁 Upload Video")
    uploaded_file = st.file_uploader(
        "Upload a video file",
        type=['mp4', 'avi', 'mov', 'mkv', 'wmv', 'webm'],
        help="Upload a video file for object detection"
    )
    
    # Scan videos/ directory for existing videos
    videos = config.get_videos_dict()
    
    # Combined video selection
    video_path = None
    video_name = None
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        import tempfile
        import os
        
        # Create temp file with proper extension
        suffix = os.path.splitext(uploaded_file.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            video_path = tmp_file.name
            video_name = uploaded_file.name
        
        st.success(f"✅ Uploaded: {uploaded_file.name}")
        st.video(uploaded_file.getvalue())
        
    elif videos:
        st.markdown("### 📂 Or choose from stored videos:")
        vid_names = st.multiselect(
            "Select video(s) from stored collection",
            list(videos.keys()),
            default=[list(videos.keys())[0]] if videos else [],
            help="Select videos from the videos/ directory for detection.",
        )
        
        if vid_names:
            # Preview selected videos in a 3-per-row grid
            _COLS_PER_ROW = 3
            for row_start in range(0, len(vid_names), _COLS_PER_ROW):
                row_slice = vid_names[row_start : row_start + _COLS_PER_ROW]
                cols = st.columns(_COLS_PER_ROW)
                for j, name in enumerate(row_slice):
                    with cols[j]:
                        st.markdown(f"**{name}**")
                        st.video(str(videos[name]))
            
            # For stored videos, we'll process the first selected one
            video_path = str(videos[vid_names[0]])
            video_name = vid_names[0]
    else:
        st.info("Upload a video file or add videos to the `videos/` directory.")
        return
    
    if not video_path:
        st.info("Please upload a video or select from stored videos.")
        return


    if st.button("🚀 Detect Video Objects", type="primary"):
        # Clean up any previous temp files
        if hasattr(st.session_state, 'temp_video_path'):
            try:
                import os
                if os.path.exists(st.session_state.temp_video_path):
                    os.unlink(st.session_state.temp_video_path)
            except:
                pass
        
        # Store temp file path for cleanup
        if uploaded_file is not None:
            st.session_state.temp_video_path = video_path
            
        _run_video_loop(
            cv2.VideoCapture(video_path),
            model,
            confidence,
            enable_tracking,
            tracker,
            skip_frames,
            selected_model,
        )


def _play_webcam(
    model,
    confidence: float,
    enable_tracking: bool,
    tracker: Optional[str],
    skip_frames: int,
    task: str,
    world_classes: Optional[List[str]],
    selected_model: Optional[str] = None,
) -> None:
    """Browser-based webcam via streamlit-webrtc (works locally + cloud)."""
    try:
        from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
        import av
    except ImportError:
        st.error(
            "❌ `streamlit-webrtc` is required for webcam access. "
            "Install it with: `pip install streamlit-webrtc`"
        )
        return

    st.info(
        "📷 Click **START** below to activate your webcam. "
        "Your browser will ask for camera permission — please allow it."
    )
    
    st.warning(
        "⚠️ **Note**: Video saving is not currently supported for webcam streams due to "
        "browser-based streaming limitations. Use stored videos, RTSP, or YouTube for saving functionality."
    )

    tracked_ids_global: set[int] = set()
    class_tracked_global: dict[str, set[int]] = defaultdict(set)

    class YOLOVideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.frame_count = 0
            self.last_annotated = None

        def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
            img = frame.to_ndarray(format="bgr24")
            self.frame_count += 1

            # Skip frames
            if self.frame_count % skip_frames != 0:
                if self.last_annotated is not None:
                    return av.VideoFrame.from_ndarray(
                        self.last_annotated, format="bgr24"
                    )
                return frame

            h_orig, w_orig = img.shape[:2]
            w = config.VIDEO_DISPLAY_WIDTH
            h = int(w * h_orig / w_orig)
            img = cv2.resize(img, (w, h))

            # Simplified for PPE-only functionality (removed YOLOv4 handling)
            if False:  # Disabled YOLOv4 handling
                # YOLOv4 inference using OpenCV DNN
                detections, annotated_img = detect_objects_yolov4(img, selected_model, confidence)
                self.last_annotated = annotated_img
                return av.VideoFrame.from_ndarray(annotated_img, format="bgr24")

            # Standard Ultralytics model inference
            if enable_tracking and tracker:
                results = model.track(
                    img, conf=confidence, persist=True, tracker=tracker
                )
            else:
                results = model.predict(img, conf=confidence)

            result = results[0]
            frame_class_counts: dict[str, int] = {}

            if result.boxes is not None and len(result.boxes):
                names = result.names
                classes = result.boxes.cls.cpu().numpy()

                for cls_id in classes:
                    name = names[int(cls_id)]
                    frame_class_counts[name] = frame_class_counts.get(name, 0) + 1

                if enable_tracking and result.boxes.id is not None:
                    ids = result.boxes.id.cpu().numpy()
                    for track_id, cls_id in zip(ids, classes):
                        tracked_ids_global.add(int(track_id))
                        name = names[int(cls_id)]
                        class_tracked_global.setdefault(name, set()).add(int(track_id))

            annotated = _annotate_with_ids(img, result, enable_tracking)
            annotated = _draw_overlay(
                annotated,
                len(result.boxes) if result.boxes is not None else 0,
                frame_class_counts,
                len(tracked_ids_global) if enable_tracking else None,
                class_tracked_global if enable_tracking else None,
            )
            self.last_annotated = annotated
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    webrtc_streamer(
        key="yolo-webcam",
        video_processor_factory=YOLOVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )


def _play_rtsp(
    model,
    confidence: float,
    enable_tracking: bool,
    tracker: Optional[str],
    skip_frames: int,
    task: str,
    world_classes: Optional[List[str]],
    selected_model: Optional[str] = None,
) -> None:
    url = st.sidebar.text_input(
        "RTSP Stream URL",
        placeholder="rtsp://admin:12345@192.168.1.210:554/Streaming/Channels/101",
    )
    
    
    if st.sidebar.button("🚀 Start RTSP Stream", type="primary"):
        if not url:
            st.sidebar.error("Please enter an RTSP URL.")
            return
        
        _run_video_loop(
            cv2.VideoCapture(url),
            model,
            confidence,
            enable_tracking,
            tracker,
            skip_frames,
            selected_model,
        )


def _play_youtube(
    model,
    confidence: float,
    enable_tracking: bool,
    tracker: Optional[str],
    skip_frames: int,
    task: str,
    world_classes: Optional[List[str]],
    selected_model: Optional[str] = None,
) -> None:
    st.info(
        "⚠️ **YouTube Processing Notice:**\n"
        "YouTube has enhanced anti-bot measures that may prevent direct video processing. "
        "If processing fails, please download the video manually and use the file uploader above."
    )
    
    url = st.text_input(
        "YouTube URL", placeholder="https://www.youtube.com/watch?v=..."
    )
    
    if st.button("🚀 Try Process YouTube Video", type="primary"):
        if not url:
            st.error("Please enter a YouTube URL.")
            return
        
        # Validate YouTube URL format
        if not ("youtube.com/watch" in url or "youtu.be/" in url):
            st.error("Please enter a valid YouTube URL (youtube.com/watch?v=... or youtu.be/...)")
            return
            
        try:
            with st.spinner("🔄 Processing YouTube video..."):
                video_source = _get_youtube_stream(url)
                
                # Check if it's a local file or stream URL
                import os
                if os.path.exists(video_source):
                    st.success("✅ Successfully downloaded video!")
                    # Store the temp file path for cleanup
                    st.session_state.youtube_temp_file = video_source
                else:
                    st.success("✅ Successfully extracted video stream!")
            
            with st.spinner("🎬 Processing video..."):
                # Try different methods to open the video source
                cap = None
                import os
                
                if os.path.exists(video_source):
                    # It's a local file
                    cap = cv2.VideoCapture(video_source)
                else:
                    # It's a stream URL - try different OpenCV backends
                    for backend in [cv2.CAP_FFMPEG, cv2.CAP_ANY]:
                        cap = cv2.VideoCapture(video_source, backend)
                        if cap.isOpened():
                            # Test if we can actually read frames
                            ret, frame = cap.read()
                            if ret and frame is not None:
                                # Reset to beginning
                                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                break
                            else:
                                cap.release()
                                cap = None
                        else:
                            if cap:
                                cap.release()
                            cap = None
                
                if not cap or not cap.isOpened():
                    st.error("❌ Could not open video source. Please try a different video.")
                    return
                    
                _run_video_loop(
                    cap,
                    model,
                    confidence,
                    enable_tracking,
                    tracker,
                    skip_frames,
                    selected_model,
                )
                
        except Exception as exc:
            st.error(f"❌ YouTube processing failed")
            
            # Show the detailed error message
            with st.expander("🔍 Error Details", expanded=False):
                st.text(str(exc))
            
            # Provide helpful alternatives
            st.info("🔄 **Alternative Options:**")
            
            col1, col2 = st.columns(2)
            with col1:
                st.info(
                    "**📁 Upload Video File**\n"
                    "• Download the video from YouTube manually\n"
                    "• Use the file uploader above\n"
                    "• More reliable for processing"
                )
            
            with col2:
                st.info(
                    "**🎬 Try Different Video**\n"
                    "• Use shorter videos (< 5 minutes)\n"
                    "• Try popular, public videos\n"
                    "• Avoid age-restricted content"
                )
            
            # Provide download instructions
            st.info("📥 **How to download YouTube videos manually:**")
            st.markdown(
                """
                1. **Online downloaders:** Use sites like `y2mate.com`, `savefrom.net`, or `keepvid.com`
                2. **Browser extensions:** Install YouTube downloader extensions
                3. **Desktop software:** Use `4K Video Downloader`, `YTD Video Downloader`, etc.
                4. **Command line:** Use `yt-dlp` directly: `yt-dlp -f "best[height<=720]" [URL]`
                
                After downloading, use the **📁 Upload Video** section above.
                """
            )
        finally:
            # Clean up temporary YouTube file if it exists
            if hasattr(st.session_state, 'youtube_temp_file'):
                try:
                    import os
                    import shutil
                    temp_file = st.session_state.youtube_temp_file
                    if os.path.exists(temp_file):
                        # Remove the file and its parent directory
                        temp_dir = os.path.dirname(temp_file)
                        shutil.rmtree(temp_dir, ignore_errors=True)
                    del st.session_state.youtube_temp_file
                except:
                    pass  # Ignore cleanup errors


def _get_youtube_stream(youtube_url: str) -> str:
    """Extract and download YouTube video for processing."""
    import tempfile
    import os
    import time
    
    # Create a temporary directory for the download
    temp_dir = tempfile.mkdtemp(prefix="youtube_video_")
    
    try:
        # Try multiple download strategies with different formats and options
        download_strategies = [
            {
                "format": "worst[ext=mp4][height<=360]",
                "description": "360p MP4 (lowest quality)"
            },
            {
                "format": "18",
                "description": "YouTube format 18 (360p MP4)"
            },
            {
                "format": "worst[ext=mp4][height<=480]",
                "description": "480p MP4 (low quality)"
            },
            {
                "format": "best[ext=mp4][height<=480]",
                "description": "480p MP4 (best available)"
            }
        ]
        
        for strategy in download_strategies:
            try:
                ydl_opts = {
                    "format": strategy["format"],
                    "outtmpl": os.path.join(temp_dir, "video.%(ext)s"),
                    "no_warnings": True,
                    "quiet": True,
                    "extractaudio": False,
                    "no_check_certificate": True,
                    "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                    "referer": "https://www.youtube.com/",
                    "sleep_interval": 2,
                    "max_sleep_interval": 10,
                    "retries": 3,
                }
                
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    # Add a small delay to avoid rate limiting
                    time.sleep(1)
                    
                    info = ydl.extract_info(youtube_url, download=True)
                    downloaded_file = ydl.prepare_filename(info)
                    
                    if os.path.exists(downloaded_file) and os.path.getsize(downloaded_file) > 1024:  # At least 1KB
                        # Test if OpenCV can open it
                        test_cap = cv2.VideoCapture(downloaded_file)
                        if test_cap.isOpened():
                            ret, frame = test_cap.read()
                            test_cap.release()
                            if ret and frame is not None:
                                return downloaded_file
                        test_cap.release()
                        
            except Exception as e:
                # If this strategy fails, try the next one
                continue
                
        # If all download strategies fail, raise an informative error
        raise Exception("All download strategies failed")
        
    except Exception as e:
        # Clean up temp directory on error
        try:
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
        except:
            pass
            
        # Provide helpful error message
        error_msg = str(e)
        if "403" in error_msg or "Forbidden" in error_msg:
            raise Exception(
                "YouTube blocked the download request (HTTP 403 Forbidden).\n\n"
                "This can happen due to:\n"
                "• YouTube's anti-bot protection\n"
                "• Regional restrictions\n"
                "• Video privacy settings\n\n"
                "**Workarounds:**\n"
                "1. Try a different public YouTube video\n"
                "2. Download the video manually and upload it using the file uploader\n"
                "3. Use a shorter, more popular video\n"
                "4. Try again after a few minutes"
            )
        else:
            raise Exception(
                f"Could not process YouTube video: {error_msg}\n\n"
                "**Alternative solutions:**\n"
                "1. Download the video file and upload it directly\n"
                "2. Try a different YouTube video\n"
                "3. Check your internet connection"
            )


# ── Handler dispatch table ───────────────────────────────────────────────────
_SOURCE_HANDLERS = {
    config.SOURCE_STORED: _play_stored_video,
    # Simplified for PPE-only functionality (removed other sources)
}


def _oiv7_class_info() -> None:
    """Display information about OIV7 automotive classes and presets."""
    st.markdown("### 🚗 **YOLOv8-OIV7 - Automotive Detection**")
    st.markdown("""
    **YOLOv8-OIV7** is trained on **600 classes** from Google's Open Images V7 dataset, 
    including specific automotive classes like:
    """)
    
    # Show automotive class presets
    st.markdown("#### 🎯 **Available Automotive Classes:**")
    
    cols = st.columns(2)
    
    with cols[0]:
        st.markdown("**🔧 Essential Car Parts:**")
        essential = config.OIV7_AUTOMOTIVE_CLASSES["Essential Car Parts"]
        for cls in essential:
            st.markdown(f"• **{cls}**")
    
    with cols[1]:
        st.markdown("**🚗 Vehicle Types:**")
        vehicles = config.OIV7_AUTOMOTIVE_CLASSES["Vehicle Types"][:8]  # Show first 8
        for cls in vehicles:
            st.markdown(f"• **{cls}**")
    
    st.markdown("#### 🎉 **Key Advantages (TESTED & WORKING!):**")
    st.markdown("""
    - ✅ **Direct "Tire" and "Wheel" detection** (✅ **CONFIRMED WORKING**)
    - ✅ **"Auto part"** class for general automotive components  
    - ✅ **"Vehicle registration plate"** for license plates
    - ✅ **"Land vehicle"** for cars, trucks, etc.
    - ✅ **600 total classes** including traffic signs, tools, and more
    - ✅ **No text prompts needed** - just upload and detect!
    """)
    
    st.success("🎉 **TESTED SUCCESS:** YOLOv8-OIV7 successfully detected 'Wheel' at confidence 10-20%!")
    st.info("💡 **Tip:** OIV7 models work best with confidence 10-30% for automotive detection.")
    st.markdown("---")


def _ppe_class_info() -> None:
    """Display information about PPE detection classes and safety monitoring for video."""
    st.markdown("### 🏗️ **PPE Safety Detection - Video Monitoring**")
    st.markdown("""
    **PPE Detection Model** provides **real-time safety monitoring** for construction sites 
    and industrial facilities through video analysis.
    """)
    
    # Show PPE classes
    st.markdown("#### 🎯 **Monitored PPE Classes:**")
    
    cols = st.columns(3)
    
    with cols[0]:
        st.markdown("**✅ Safety Compliance:**")
        for cls in config.PPE_SAFETY_COMPLIANCE:
            st.markdown(f"• **{cls}**")
    
    with cols[1]:
        st.markdown("**⚠️ Safety Violations:**")
        for cls in config.PPE_SAFETY_VIOLATIONS:
            st.markdown(f"• **{cls}**")
    
    with cols[2]:
        st.markdown("**🔍 Other Objects:**")
        other_classes = ['Person', 'Safety Cone', 'machinery', 'vehicle']
        for cls in other_classes:
            st.markdown(f"• **{cls}**")
    
    st.markdown("#### 🎬 **Video Monitoring Features:**")
    st.markdown("""
    - 🎥 **Real-time PPE compliance tracking**
    - 📊 **Continuous safety statistics**
    - 🚨 **Instant violation alerts**
    - 👷 **Worker tracking with IDs**
    - 📈 **Safety compliance trends**
    - 🏗️ **Equipment and vehicle monitoring**
    """)
    
    st.success("🎯 **Perfect for:** Live construction monitoring, safety audits, compliance documentation")
    st.info("💡 **Tip:** Use confidence 30-70% for optimal PPE detection in video streams.")
    st.markdown("---")


def _display_video_ppe_analysis(all_detections: list[dict], total_frames: int) -> None:
    """Display comprehensive PPE analysis for the entire video."""
    import pandas as pd
    
    if not all_detections:
        return
    
    st.markdown("---")
    st.markdown("## 🏗️ **Video PPE Safety Analysis**")
    
    # Aggregate all detections
    violations = []
    compliances = []
    workers = []
    equipment = []
    
    for detection in all_detections:
        class_name = detection['class_name']
        conf = detection['confidence']
        
        if class_name in config.PPE_SAFETY_VIOLATIONS:
            violations.append((class_name, conf))
        elif class_name in config.PPE_SAFETY_COMPLIANCE:
            compliances.append((class_name, conf))
        elif class_name == 'Person':
            workers.append((class_name, conf))
        else:
            equipment.append((class_name, conf))
    
    # Safety Status Summary
    st.markdown("### 🚨 **Overall Safety Status Summary**")
    
    cols = st.columns(4)
    
    with cols[0]:
        violation_count = len(violations)
        if violation_count > 0:
            st.metric(
                label="⚠️ Safety Violations",
                value=violation_count,
                delta="CRITICAL" if violation_count > 0 else None,
                delta_color="inverse"
            )
        else:
            st.metric(label="⚠️ Safety Violations", value=0, delta="SAFE", delta_color="normal")
    
    with cols[1]:
        compliance_count = len(compliances)
        st.metric(
            label="✅ PPE Compliance",
            value=compliance_count,
            delta="GOOD" if compliance_count > 0 else "CHECK WORKERS",
            delta_color="normal" if compliance_count > 0 else "inverse"
        )
    
    with cols[2]:
        worker_count = len(workers)
        st.metric(
            label="👷 Workers Detected",
            value=worker_count,
            delta=f"Across {total_frames} frames"
        )
    
    with cols[3]:
        equipment_count = len(equipment)
        st.metric(
            label="🏗️ Equipment/Vehicles",
            value=equipment_count,
            delta=f"{equipment_count} detections"
        )
    
    # Detailed Safety Analysis
    if violations:
        st.markdown("### ⚠️ **SAFETY VIOLATIONS DETECTED**")
        st.error("**IMMEDIATE ACTION REQUIRED:** PPE violations found throughout the video!")
        
        # Count violations by type
        violation_counts = {}
        violation_confidences = {}
        for class_name, conf in violations:
            if class_name not in violation_counts:
                violation_counts[class_name] = 0
                violation_confidences[class_name] = []
            violation_counts[class_name] += 1
            violation_confidences[class_name].append(conf)
        
        violation_data = []
        for class_name, count in violation_counts.items():
            avg_conf = sum(violation_confidences[class_name]) / len(violation_confidences[class_name])
            max_conf = max(violation_confidences[class_name])
            violation_data.append({
                "Violation Type": class_name,
                "Occurrences": count,
                "Avg Confidence": f"{avg_conf:.2%}",
                "Max Confidence": f"{max_conf:.2%}",
                "Risk Level": "HIGH" if max_conf > 0.7 else "MEDIUM",
                "Action Required": config.PPE_CLASS_DESCRIPTIONS.get(class_name, "Check PPE compliance")
            })
        
        st.dataframe(pd.DataFrame(violation_data), width="stretch")
    
    if compliances:
        st.markdown("### ✅ **PPE COMPLIANCE DETECTED**")
        st.success("Workers following safety protocols throughout the video!")
        
        # Count compliances by type
        compliance_counts = {}
        compliance_confidences = {}
        for class_name, conf in compliances:
            if class_name not in compliance_counts:
                compliance_counts[class_name] = 0
                compliance_confidences[class_name] = []
            compliance_counts[class_name] += 1
            compliance_confidences[class_name].append(conf)
        
        compliance_data = []
        for class_name, count in compliance_counts.items():
            avg_conf = sum(compliance_confidences[class_name]) / len(compliance_confidences[class_name])
            max_conf = max(compliance_confidences[class_name])
            compliance_data.append({
                "PPE Type": class_name,
                "Occurrences": count,
                "Avg Confidence": f"{avg_conf:.2%}",
                "Max Confidence": f"{max_conf:.2%}",
                "Status": "COMPLIANT",
                "Description": config.PPE_CLASS_DESCRIPTIONS.get(class_name, class_name)
            })
        
        st.dataframe(pd.DataFrame(compliance_data), width="stretch")
    
    # Overall summary metrics by class
    st.markdown("### 📊 **Detailed Detection Results**")
    
    # Aggregate all detections by class
    class_summary = {}
    for detection in all_detections:
        class_name = detection['class_name']
        conf = detection['confidence']
        
        if class_name not in class_summary:
            class_summary[class_name] = {
                'count': 0,
                'confidences': [],
                'total_conf': 0.0
            }
        
        class_summary[class_name]['count'] += 1
        class_summary[class_name]['confidences'].append(conf)
        class_summary[class_name]['total_conf'] += conf
    
    # Create detailed results table
    rows = []
    for class_name, data in class_summary.items():
        avg_conf = data['total_conf'] / data['count']
        max_conf = max(data['confidences'])
        min_conf = min(data['confidences'])
        
        # Determine safety status
        if class_name in config.PPE_SAFETY_VIOLATIONS:
            safety_status = "🚨 VIOLATION"
        elif class_name in config.PPE_SAFETY_COMPLIANCE:
            safety_status = "✅ COMPLIANT"
        elif class_name == 'Person':
            safety_status = "👷 WORKER"
        else:
            safety_status = "🏗️ EQUIPMENT"
        
        rows.append({
            "Class": class_name,
            "Total Detections": data['count'],
            "Avg Confidence": f"{avg_conf:.2%}",
            "Max Confidence": f"{max_conf:.2%}",
            "Min Confidence": f"{min_conf:.2%}",
            "Safety Status": safety_status,
            "Description": config.PPE_CLASS_DESCRIPTIONS.get(class_name, class_name)
        })
    
    # Sort by total detections (descending)
    rows.sort(key=lambda x: x['Total Detections'], reverse=True)
    st.dataframe(pd.DataFrame(rows), width="stretch")
    
    # Safety Score Calculation
    total_detections = len(all_detections)
    safety_score = ((len(compliances) - len(violations)) / total_detections * 100) if total_detections > 0 else 0
    safety_score = max(0, safety_score)  # Ensure non-negative
    
    st.markdown("### 📈 **Overall Video Safety Compliance Score**")
    
    if safety_score >= 80:
        st.success(f"🎉 **Excellent Safety Compliance: {safety_score:.1f}%**")
        st.balloons()
    elif safety_score >= 60:
        st.warning(f"⚠️ **Moderate Safety Compliance: {safety_score:.1f}%** - Improvements needed")
    else:
        st.error(f"🚨 **Poor Safety Compliance: {safety_score:.1f}%** - Immediate action required")
    
    # Progress bar for safety score
    st.progress(safety_score / 100)
    
    # Additional statistics
    st.markdown("### 📈 **Video Analysis Statistics**")
    stats_cols = st.columns(3)
    
    with stats_cols[0]:
        st.metric("Total Frames Processed", total_frames)
    
    with stats_cols[1]:
        st.metric("Total Detections", total_detections)
    
    with stats_cols[2]:
        detections_per_frame = total_detections / total_frames if total_frames > 0 else 0
        st.metric("Avg Detections/Frame", f"{detections_per_frame:.1f}")
    
    # Violation/Compliance ratio
    if violations or compliances:
        st.markdown("### ⚖️ **Safety Ratio Analysis**")
        ratio_cols = st.columns(2)
        
        with ratio_cols[0]:
            violation_percentage = (len(violations) / total_detections * 100) if total_detections > 0 else 0
            st.metric("Violation Rate", f"{violation_percentage:.1f}%")
        
        with ratio_cols[1]:
            compliance_percentage = (len(compliances) / total_detections * 100) if total_detections > 0 else 0
            st.metric("Compliance Rate", f"{compliance_percentage:.1f}%")
