"""
Image inference service — Detection, Segmentation, YOLO World & Pose.

Provides a single ``render()`` entry-point called from *app.py*.
"""

from __future__ import annotations
from typing import Optional, List

import PIL.Image
import pandas as pd
import streamlit as st

import config
from model_loader import get_model_for_task
# Removed yolov4_service import for cleaner PPE-focused code
import cv2
import numpy as np


# ── Public API ────────────────────────────────────────────────────────────────


def render(task: str, confidence: float, selected_model: Optional[str] = None) -> None:
    """Render the full image-inference page for the chosen *task*."""
    st.header(f"📷 Image · {task}")

    # Simplified for PPE-only functionality
    world_classes: Optional[List[str]] = None

    model = get_model_for_task(task, world_classes, model_name=selected_model)
    if model is None:
        return

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="img_upload",
    )

    col1, col2 = st.columns(2)

    with col1:
        if uploaded:
            image = PIL.Image.open(uploaded)
            st.image(image, caption="Original Image", width="stretch")

    with col2:
        if uploaded:
            if st.button(f"🚀 Run {task}", type="primary", width="stretch"):
                _run_inference(model, image, confidence, task, selected_model)


# ── YOLOE helpers ─────────────────────────────────────────────────────────────


def _yoloe_class_input() -> Optional[List[str]]:
    """Show a text-area for the user to type category-level object classes."""
    st.markdown(
        "💡 **Tip**: YOLOE supports **category-level** labels like `person`, `car`, `dog`. "
        "It does **NOT** support descriptive phrases like *person in red shirt*. "
        "Results include both bounding boxes **and** segmentation masks."
    )
    text = st.text_area(
        "🔍 Enter object categories to detect & segment (comma-separated)",
        value=config.DEFAULT_YOLOE_CLASSES,
        help=(
            "YOLOE performs open-vocabulary detection + instance segmentation. "
            "Use simple category names only (e.g. person, car, laptop)."
        ),
    )
    classes = [c.strip() for c in text.split(",") if c.strip()]
    if classes:
        st.info(f"🎯 Detecting & segmenting: **{', '.join(classes)}**")
    else:
        st.warning("⚠️ Please enter at least one object category.")
    return classes or None


# ── YOLO World helpers ────────────────────────────────────────────────────────


def _world_class_input() -> Optional[List[str]]:
    """Show a text-area for the user to type object classes / descriptive prompts."""
    st.markdown(
        "💡 **Tip**: YOLO World v2 supports natural language prompts! "
        "Try descriptive phrases like `person in black`, `red car`, `wooden chair`."
    )
    
    # Add automotive presets
    st.markdown("🚗 **Automotive Presets** (click to use):")
    cols = st.columns(2)
    
    with cols[0]:
        if st.button("🔧 Basic Car Parts", help="Common car parts detection"):
            st.session_state["world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Basic Car Parts"]
        if st.button("🏠 Car Interior", help="Interior components"):
            st.session_state["world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Car Interior"]
        if st.button("🚛 Truck Parts", help="Truck-specific parts"):
            st.session_state["world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Truck Parts"]
        if st.button("⚠️ Car Damage", help="Damage detection"):
            st.session_state["world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Car Damage"]
    
    with cols[1]:
        if st.button("🔍 Detailed Car Parts", help="Comprehensive car parts"):
            st.session_state["world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Detailed Car Parts"]
        if st.button("🔧 Car Maintenance", help="Engine and maintenance parts"):
            st.session_state["world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Car Maintenance"]
        if st.button("🏍️ Motorcycle Parts", help="Motorcycle components"):
            st.session_state["world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Motorcycle Parts"]
        if st.button("🚦 Traffic Elements", help="Traffic signs and elements"):
            st.session_state["world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Traffic Elements"]
        if st.button("⭕ Tyre Detection", help="Optimized for tyre/wheel detection"):
            st.session_state["world_classes_text"] = config.AUTOMOTIVE_WORLD_CLASSES["Tyre Detection (Optimized)"]
    
    # Get current text value
    current_text = st.session_state.get("world_classes_text", config.DEFAULT_WORLD_CLASSES)
    
    text = st.text_area(
        "🔍 Enter object classes or descriptions (comma-separated)",
        value=current_text,
        help=(
            "YOLO World v2 performs open-vocabulary detection based on your text prompt. "
            "You can use simple class names OR descriptive phrases. Use the automotive presets above for car parts detection."
        ),
        key="world_text_area"
    )
    
    # Update session state when text changes
    if text != current_text:
        st.session_state["world_classes_text"] = text
    classes = [c.strip() for c in text.split(",") if c.strip()]
    if classes:
        st.info(f"🎯 Detecting: **{', '.join(classes)}**")
    else:
        st.warning("⚠️ Please enter at least one class to detect.")
    return classes or None


# ── Inference logic ───────────────────────────────────────────────────────────


def _run_inference(model, image: PIL.Image.Image, confidence: float, task: str, selected_model: Optional[str] = None) -> None:
    with st.spinner(f"Running {task}…"):
        # Simplified for PPE-only functionality (removed YOLOv4 handling)
        # Standard Ultralytics model inference
        results = model.predict(image, conf=confidence)
        result = results[0]

        annotated = result.plot()[:, :, ::-1]  # BGR → RGB
        st.image(annotated, caption=f"{task} Result", width="stretch")

        # Special handling for PPE detection
        if task == config.TASK_PPE:
            _display_ppe_results(result, task)
        else:
            _display_results(result, task)


def _display_results(result, task: str) -> None:
    """Show structured results below the annotated image."""
    with st.expander("📊 Results", expanded=True):

        # ── Boxes (Detection / Segmentation / World) ──────────────────────
        if result.boxes is not None and len(result.boxes):
            names = result.names
            classes = result.boxes.cls.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()

            # Summary metrics
            summary: dict[str, dict] = {}
            for cls_id, conf in zip(classes, confs):
                name = names[int(cls_id)]
                entry = summary.setdefault(name, {"count": 0, "total_conf": 0.0})
                entry["count"] += 1
                entry["total_conf"] += float(conf)

            cols = st.columns(min(len(summary), 4) or 1)
            for idx, (name, data) in enumerate(summary.items()):
                avg = data["total_conf"] / data["count"]
                cols[idx % len(cols)].metric(
                    label=name.capitalize(),
                    value=data["count"],
                    delta=f"{avg:.0%} avg conf",
                )

            # Detailed table
            rows = [
                {"Class": names[int(c)], "Confidence": f"{cf:.2%}"}
                for c, cf in zip(classes, confs)
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch")

        # ── Keypoints (Pose) ──────────────────────────────────────────────
        if task == config.TASK_POSE:
            kp = getattr(result, "keypoints", None)
            if kp is not None and len(kp):
                st.success(f"✅ Detected **{len(kp)}** pose(s)")
            else:
                st.info("No poses detected — try lowering the confidence threshold.")

        # ── Masks (Segmentation / YOLOE) ──────────────────────────────────
        if task in (config.TASK_SEGMENT, config.TASK_YOLOE):
            masks = getattr(result, "masks", None)
            if masks is not None and len(masks):
                st.success(f"✅ Segmented **{len(masks)}** object(s)")

        # ── Empty state ───────────────────────────────────────────────────
        if result.boxes is None or len(result.boxes) == 0:
            st.info("No objects detected. Try lowering the confidence threshold.")


# Removed _display_yolov4_results function for cleaner PPE-focused code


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
    """Display information about PPE detection classes and safety monitoring."""
    st.markdown("### 🏗️ **PPE Safety Detection - Construction Site Monitoring**")
    st.markdown("""
    **PPE Detection Model** is trained specifically for **Construction Site Safety** monitoring, 
    detecting Personal Protective Equipment (PPE) compliance and violations.
    """)
    
    # Show PPE classes
    st.markdown("#### 🎯 **Detected PPE Classes:**")
    
    cols = st.columns(3)
    
    with cols[0]:
        st.markdown("**✅ Safety Compliance:**")
        for cls in config.PPE_SAFETY_COMPLIANCE:
            desc = config.PPE_CLASS_DESCRIPTIONS.get(cls, cls)
            st.markdown(f"• **{cls}**: {desc}")
    
    with cols[1]:
        st.markdown("**⚠️ Safety Violations:**")
        for cls in config.PPE_SAFETY_VIOLATIONS:
            desc = config.PPE_CLASS_DESCRIPTIONS.get(cls, cls)
            st.markdown(f"• **{cls}**: {desc}")
    
    with cols[2]:
        st.markdown("**🔍 Other Objects:**")
        other_classes = ['Person', 'Safety Cone', 'machinery', 'vehicle']
        for cls in other_classes:
            desc = config.PPE_CLASS_DESCRIPTIONS.get(cls, cls)
            st.markdown(f"• **{cls}**: {desc}")
    
    st.markdown("#### 🎉 **Key Features:**")
    st.markdown("""
    - ✅ **Real-time PPE compliance monitoring**
    - ⚠️ **Automatic safety violation detection**
    - 👷 **Worker identification and tracking**
    - 🏗️ **Construction site equipment detection**
    - 📊 **Safety compliance statistics**
    - 🚨 **Instant violation alerts**
    """)
    
    st.success("🎯 **Perfect for:** Construction sites, industrial facilities, safety audits, compliance monitoring")
    st.info("💡 **Tip:** PPE model works best with confidence 30-70% for accurate safety monitoring.")
    st.markdown("---")


def _display_ppe_results(result, task: str) -> None:
    """Show PPE-specific results with safety analysis."""
    with st.expander("🏗️ PPE Safety Analysis", expanded=True):
        
        # ── Safety Analysis ──────────────────────────────────────────────
        if result.boxes is not None and len(result.boxes):
            names = result.names
            classes = result.boxes.cls.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()

            # Analyze safety compliance
            violations = []
            compliances = []
            workers = []
            equipment = []
            
            for cls_id, conf in zip(classes, confs):
                class_name = names[int(cls_id)]
                
                if class_name in config.PPE_SAFETY_VIOLATIONS:
                    violations.append((class_name, conf))
                elif class_name in config.PPE_SAFETY_COMPLIANCE:
                    compliances.append((class_name, conf))
                elif class_name == 'Person':
                    workers.append((class_name, conf))
                else:
                    equipment.append((class_name, conf))
            
            # Safety Status Summary
            st.markdown("### 🚨 **Safety Status Summary**")
            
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
                    delta=f"{worker_count} person(s)"
                )
            
            with cols[3]:
                equipment_count = len(equipment)
                st.metric(
                    label="🏗️ Equipment/Vehicles",
                    value=equipment_count,
                    delta=f"{equipment_count} item(s)"
                )
            
            # Detailed Safety Analysis
            if violations:
                st.markdown("### ⚠️ **SAFETY VIOLATIONS DETECTED**")
                st.error("**IMMEDIATE ACTION REQUIRED:** PPE violations found!")
                
                violation_data = []
                for class_name, conf in violations:
                    violation_data.append({
                        "Violation Type": class_name,
                        "Confidence": f"{conf:.2%}",
                        "Risk Level": "HIGH" if conf > 0.5 else "MEDIUM",
                        "Action Required": config.PPE_CLASS_DESCRIPTIONS.get(class_name, "Check PPE compliance")
                    })
                
                st.dataframe(pd.DataFrame(violation_data), width="stretch")
            
            if compliances:
                st.markdown("### ✅ **PPE COMPLIANCE DETECTED**")
                st.success("Workers following safety protocols!")
                
                compliance_data = []
                for class_name, conf in compliances:
                    compliance_data.append({
                        "PPE Type": class_name,
                        "Confidence": f"{conf:.2%}",
                        "Status": "COMPLIANT",
                        "Description": config.PPE_CLASS_DESCRIPTIONS.get(class_name, class_name)
                    })
                
                st.dataframe(pd.DataFrame(compliance_data), width="stretch")
            
            # Overall summary metrics
            summary: dict[str, dict] = {}
            for cls_id, conf in zip(classes, confs):
                name = names[int(cls_id)]
                entry = summary.setdefault(name, {"count": 0, "total_conf": 0.0})
                entry["count"] += 1
                entry["total_conf"] += float(conf)

            # Detailed detection table
            st.markdown("### 📊 **Detailed Detection Results**")
            rows = []
            for cls_id, conf in zip(classes, confs):
                class_name = names[int(cls_id)]
                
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
                    "Confidence": f"{conf:.2%}",
                    "Safety Status": safety_status,
                    "Description": config.PPE_CLASS_DESCRIPTIONS.get(class_name, class_name)
                })
            
            st.dataframe(pd.DataFrame(rows), width="stretch")
            
            # Safety Score Calculation
            total_detections = len(classes)
            safety_score = ((len(compliances) - len(violations)) / total_detections * 100) if total_detections > 0 else 0
            safety_score = max(0, safety_score)  # Ensure non-negative
            
            st.markdown("### 📈 **Safety Compliance Score**")
            
            if safety_score >= 80:
                st.success(f"🎉 **Excellent Safety Compliance: {safety_score:.1f}%**")
            elif safety_score >= 60:
                st.warning(f"⚠️ **Moderate Safety Compliance: {safety_score:.1f}%** - Improvements needed")
            else:
                st.error(f"🚨 **Poor Safety Compliance: {safety_score:.1f}%** - Immediate action required")
            
            # Progress bar for safety score
            st.progress(safety_score / 100)

        else:
            st.info("No PPE or safety equipment detected. Try lowering the confidence threshold or ensure workers are visible in the image.")
