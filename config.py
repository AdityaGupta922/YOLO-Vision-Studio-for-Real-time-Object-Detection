"""
Configuration hub for YOLO Vision Studio.
All paths, model configs, UI settings, and constants are defined here.
"""

from pathlib import Path
import os
import sys

# ─── Paths ───────────────────────────────────────────────────────────────────
FILE = Path(__file__).resolve()
ROOT = FILE.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

ASSETS_DIR = ROOT / "assets"
IMAGES_DIR = ROOT / "images"
VIDEOS_DIR = ROOT / "videos"
WEIGHTS_DIR = ROOT / "weights"

# Ensure directories exist
WEIGHTS_DIR.mkdir(exist_ok=True)

# ─── App Metadata ────────────────────────────────────────────────────────────
APP_TITLE = "YOLO Vision Studio"
APP_ICON = "🔬"
APP_VERSION = "2.1.0"
APP_DESCRIPTION = (
    "Leveraging YOLO model for real-time PPE compliance monitoring for construction & manufacturing environments, "
    "enabling automated detection of different PPEs like Hardhats, Safety Vests, and Face Masks, etc with production-grade performance."
)

# ─── Inference Modes ─────────────────────────────────────────────────────────
MODE_IMAGE = "📷 Image Inference"
MODE_VIDEO = "🎬 Video Inference"
MODES_LIST = [MODE_IMAGE, MODE_VIDEO]

# ─── Tasks ───────────────────────────────────────────────────────────────────
TASK_PPE = "🏗️ PPE Safety Detection"
# Simplified for PPE-only functionality
TASKS_LIST_ALL = [TASK_PPE]
TASKS_LIST = [TASK_PPE]

# ─── Video Sources ───────────────────────────────────────────────────────────
SOURCE_STORED = "Stored Video"
# Simplified for stored video only
VIDEO_SOURCES_ALL = [SOURCE_STORED]
VIDEO_SOURCES = [SOURCE_STORED]

# ─── Model Catalog ────────────────────────────────────────────────────────────
# Each task has a dict of {display_label: model_filename}.
# Ultralytics auto-downloads any model not already in weights/.

# Removed unused model definitions for cleaner PPE-focused code

# PPE Detection models (Construction Site Safety)
PPE_MODELS = {
    "PPE-YOLOv8 (Construction Safety)": "ppe_best.pt",
}


# PPE Detection: Construction Site Safety
PPE_MODEL = "ppe_best.pt"

# ─── Default Assets ──────────────────────────────────────────────────────────
DEFAULT_IMAGE = IMAGES_DIR / "office_4.jpg"
DEFAULT_DETECT_IMAGE = IMAGES_DIR / "office_4_detected.jpg"

# ─── Video Catalog ───────────────────────────────────────────────────────────
_VIDEO_EXTENSIONS = ("*.mp4", "*.avi", "*.mkv", "*.mov", "*.wmv", "*.webm")

def get_videos_dict() -> dict[str, Path]:
    """Scan ``videos/`` directory each time so newly added files appear."""
    if not VIDEOS_DIR.exists():
        return {}
    vids: dict[str, Path] = {}
    for ext in _VIDEO_EXTENSIONS:
        for p in sorted(VIDEOS_DIR.glob(ext)):
            vids[p.stem] = p
    return dict(sorted(vids.items()))


# Kept for backward compat — but prefer get_videos_dict()
VIDEOS_DICT = get_videos_dict()

# ─── Inference Defaults ──────────────────────────────────────────────────────
DEFAULT_CONFIDENCE = 0.40
DEFAULT_IOU = 0.50
MIN_CONFIDENCE = 10  # slider min (%)
MAX_CONFIDENCE = 100  # slider max (%)
VIDEO_DISPLAY_WIDTH = 720
WEBCAM_PATH = 0

# ─── Skip Frames ─────────────────────────────────────────────────────────────
DEFAULT_SKIP_FRAMES = 1  # process every frame
MIN_SKIP_FRAMES = 1
MAX_SKIP_FRAMES = 8

# ─── Tracker Config ──────────────────────────────────────────────────────────
TRACKER_BYTETRACK = "bytetrack.yaml"
TRACKER_BOTSORT = "botsort.yaml"
TRACKERS_LIST = [TRACKER_BYTETRACK, TRACKER_BOTSORT]

# ─── YOLO World v2 Defaults ───────────────────────────────────────────────────
# Supports natural language prompts like "person in black", "red car", etc.
DEFAULT_WORLD_CLASSES = "person, car, dog, cat, chair, table, laptop, phone"

# Automotive-specific class presets for YOLO-World
AUTOMOTIVE_WORLD_CLASSES = {
    "Basic Car Parts": "car, round object, circular object, windshield, headlight, taillight, door, mirror, bumper, license plate",
    "Detailed Car Parts": "round object, circular object, black circle, windshield, side window, headlight, taillight, brake light, turn signal, door handle, side mirror, rearview mirror, front bumper, rear bumper, license plate, grille, hood, trunk, roof, antenna",
    "Car Interior": "steering wheel, dashboard, gear shift, seat, seatbelt, rearview mirror, speedometer, radio, air conditioning, cup holder, glove compartment",
    "Car Maintenance": "engine, battery, oil cap, brake disc, brake pad, spark plug, air filter, exhaust pipe, radiator, alternator, starter motor",
    "Truck Parts": "truck, truck tyre, truck wheel, truck cabin, truck bed, truck bumper, truck headlight, truck mirror, truck door, cargo area",
    "Motorcycle Parts": "motorcycle, motorcycle wheel, motorcycle tyre, motorcycle headlight, motorcycle mirror, motorcycle seat, motorcycle handlebar, motorcycle exhaust",
    "Car Damage": "dent, scratch, broken headlight, cracked windshield, flat tyre, damaged bumper, rust, broken mirror, missing part",
    "Traffic Elements": "traffic light, stop sign, speed limit sign, road sign, traffic cone, road barrier, crosswalk, parking meter, street lamp",
    "Tyre Detection (Optimized)": "round object, circular object, black circle, rubber object, wheel rim, black round shape, circular rubber"
}

# ─── YOLOE Defaults ──────────────────────────────────────────────────────────
# YOLOE supports category-level text prompts (NOT descriptive phrases).
# Unlike YOLO World v2, YOLOE provides detection + segmentation masks.
DEFAULT_YOLOE_CLASSES = "person, car, dog, cat, chair, table, laptop, phone"

# ─── Open Images V7 Automotive Classes ─────────────────────────────────────────
# YOLO26-OIV7 is trained on 600 classes from Google's Open Images V7 dataset
# These are the specific automotive-related classes available
OIV7_AUTOMOTIVE_CLASSES = {
    "Essential Car Parts": [
        "Tire", "Wheel", "Car", "Vehicle", "Truck", "Van", "Bus",
        "Vehicle registration plate", "Steering wheel", "Auto part"
    ],
    "Car Body & Exterior": [
        "Car", "Tire", "Wheel", "Vehicle registration plate", "Auto part",
        "Window", "Door", "Mirror"
    ],
    "Vehicle Types": [
        "Car", "Truck", "Van", "Bus", "Motorcycle", "Bicycle", 
        "Ambulance", "Fire engine", "Police car", "Taxi"
    ],
    "Traffic & Road": [
        "Traffic light", "Traffic sign", "Stop sign", "Street light",
        "Road", "Parking meter"
    ],
    "All Automotive (Comprehensive)": [
        "Tire", "Wheel", "Car", "Vehicle", "Truck", "Van", "Bus",
        "Vehicle registration plate", "Steering wheel", "Auto part",
        "Window", "Door", "Mirror", "Motorcycle", "Bicycle",
        "Traffic light", "Traffic sign", "Stop sign", "Street light"
    ]
}

# ─── PPE Detection Classes ─────────────────────────────────────────────────────
# Classes from Construction Site Safety PPE Detection model
PPE_CLASSES = [
    'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 
    'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle'
]

PPE_CLASS_DESCRIPTIONS = {
    'Hardhat': 'Worker wearing safety helmet',
    'Mask': 'Worker wearing face mask/respirator',
    'NO-Hardhat': 'Worker NOT wearing safety helmet',
    'NO-Mask': 'Worker NOT wearing face mask',
    'NO-Safety Vest': 'Worker NOT wearing safety vest',
    'Person': 'Person/Worker detected',
    'Safety Cone': 'Traffic/Safety cone',
    'Safety Vest': 'Worker wearing safety vest',
    'machinery': 'Construction machinery',
    'vehicle': 'Construction vehicle'
}

PPE_SAFETY_VIOLATIONS = ['NO-Hardhat', 'NO-Mask', 'NO-Safety Vest']
PPE_SAFETY_COMPLIANCE = ['Hardhat', 'Mask', 'Safety Vest']

# Color coding for different PPE classes (for visualization)
PPE_COLORS = {
    'Hardhat': '#00FF00',        # Green - Safe
    'Mask': '#00FF00',           # Green - Safe
    'Safety Vest': '#00FF00',    # Green - Safe
    'NO-Hardhat': '#FF0000',     # Red - Violation
    'NO-Mask': '#FF0000',        # Red - Violation
    'NO-Safety Vest': '#FF0000', # Red - Violation
    'Person': '#FFFF00',         # Yellow - Neutral
    'Safety Cone': '#FFA500',    # Orange - Equipment
    'machinery': '#800080',      # Purple - Machinery
    'vehicle': '#0000FF'         # Blue - Vehicle
}


def resolve_model_path(model_name: str) -> str:
    """Return local weights path if it exists, else the bare name for auto-download.

    After auto-download, call ``sweep_stray_weights()`` to move any
    ``.pt`` files that landed in the project root into ``weights/``.
    """
    local = WEIGHTS_DIR / model_name
    if local.exists():
        return str(local)
    # Not in weights/ yet — check project root (old download location)
    root_copy = ROOT / model_name
    if root_copy.exists():
        root_copy.rename(local)
        return str(local)
    # Will be auto-downloaded to CWD; return bare name
    return model_name


def sweep_stray_weights() -> None:
    """Move any ``.pt`` files from the project root into ``weights/``."""
    for pt_file in ROOT.glob("*.pt"):
        dest = WEIGHTS_DIR / pt_file.name
        if not dest.exists():
            pt_file.rename(dest)


def get_model_catalog(task: str) -> dict[str, str]:
    """Return ``{display_label: filename}`` for the given *task*."""
    # Simplified for PPE-only functionality
    return PPE_MODELS
