# YOLO Vision Studio - Complete Architecture Diagrams

This document contains comprehensive Mermaid diagrams that visualize the entire architecture and flow of the YOLO Vision Studio application.

## 🏗️ Complete System Architecture

```mermaid
graph TB
    subgraph "🌐 User Interface Layer"
        UI[Streamlit Web Interface]
        SB[Sidebar Controls]
        MC[Main Content Area]
        WIDGETS[UI Widgets & Components]
    end
    
    subgraph "🎯 Application Orchestration Layer"
        APP[app.py - Main Entry Point]
        ROUTER[Request Router]
        STATE[Session State Manager]
    end
    
    subgraph "⚙️ Configuration Layer"
        CONFIG[config.py - Central Config]
        CATALOGS[Model Catalogs]
        CONSTANTS[App Constants]
        PATHS[Path Management]
    end
    
    subgraph "🔧 Service Layer"
        IS[image_service.py]
        VS[video_service.py]
        ML[model_loader.py]
        YV4[yolov4_service.py]
    end
    
    subgraph "🧠 Model Management Layer"
        CACHE[Model Cache]
        LOADER[Dynamic Model Loader]
        VALIDATOR[Model Validator]
    end
    
    subgraph "🤖 AI/ML Model Layer"
        ULTRA[Ultralytics YOLO Models]
        DARKNET[YOLOv4 Darknet Models]
        WORLD[YOLO World v2 Models]
        OIV7[YOLOv8-OIV7 Models]
        RTDETR[RT-DETR Models]
        YOLOE[YOLOE Models]
    end
    
    subgraph "🎬 Video Processing Layer"
        SOURCES[Video Sources]
        STREAM[Stream Processors]
        TRACKING[Object Tracking]
        METRICS[Live Metrics]
    end
    
    subgraph "📊 Processing & Analytics Layer"
        INFERENCE[Inference Engine]
        POSTPROC[Post-Processing]
        ANNOTATION[Frame Annotation]
        PERF[Performance Monitor]
    end
    
    subgraph "💾 Data & Storage Layer"
        WEIGHTS[Model Weights]
        VIDEOS[Video Files]
        IMAGES[Image Assets]
        CONFIGS[Configuration Files]
    end
    
    subgraph "🔌 External Integrations"
        WEBCAM[Browser WebRTC]
        RTSP[RTSP Streams]
        YOUTUBE[YouTube Videos]
        OPENCV[OpenCV Backend]
    end
    
    %% User Interface Connections
    UI --> APP
    SB --> CONFIG
    MC --> IS
    MC --> VS
    WIDGETS --> STATE
    
    %% Application Layer Connections
    APP --> ROUTER
    APP --> CONFIG
    ROUTER --> IS
    ROUTER --> VS
    STATE --> CACHE
    
    %% Configuration Connections
    CONFIG --> CATALOGS
    CONFIG --> CONSTANTS
    CONFIG --> PATHS
    CATALOGS --> ML
    
    %% Service Layer Connections
    IS --> ML
    VS --> ML
    IS --> YV4
    VS --> YV4
    VS --> SOURCES
    VS --> TRACKING
    
    %% Model Management Connections
    ML --> CACHE
    ML --> LOADER
    ML --> VALIDATOR
    LOADER --> ULTRA
    LOADER --> DARKNET
    LOADER --> WORLD
    LOADER --> OIV7
    LOADER --> RTDETR
    LOADER --> YOLOE
    
    %% Video Processing Connections
    SOURCES --> WEBCAM
    SOURCES --> RTSP
    SOURCES --> YOUTUBE
    SOURCES --> VIDEOS
    STREAM --> OPENCV
    TRACKING --> METRICS
    
    %% Processing Connections
    INFERENCE --> POSTPROC
    POSTPROC --> ANNOTATION
    ANNOTATION --> PERF
    ULTRA --> INFERENCE
    DARKNET --> INFERENCE
    WORLD --> INFERENCE
    OIV7 --> INFERENCE
    RTDETR --> INFERENCE
    YOLOE --> INFERENCE
    
    %% Data Layer Connections
    ULTRA --> WEIGHTS
    DARKNET --> WEIGHTS
    WORLD --> WEIGHTS
    OIV7 --> WEIGHTS
    RTDETR --> WEIGHTS
    YOLOE --> WEIGHTS
    SOURCES --> VIDEOS
    IS --> IMAGES
    CONFIG --> CONFIGS
    
    %% Styling
    classDef uiLayer fill:#e1f5fe
    classDef appLayer fill:#f3e5f5
    classDef configLayer fill:#e8f5e8
    classDef serviceLayer fill:#fff3e0
    classDef modelLayer fill:#fce4ec
    classDef videoLayer fill:#f1f8e9
    classDef processLayer fill:#e0f2f1
    classDef dataLayer fill:#fafafa
    classDef externalLayer fill:#fff8e1
    
    class UI,SB,MC,WIDGETS uiLayer
    class APP,ROUTER,STATE appLayer
    class CONFIG,CATALOGS,CONSTANTS,PATHS configLayer
    class IS,VS,ML,YV4 serviceLayer
    class CACHE,LOADER,VALIDATOR modelLayer
    class SOURCES,STREAM,TRACKING,METRICS videoLayer
    class INFERENCE,POSTPROC,ANNOTATION,PERF processLayer
    class WEIGHTS,VIDEOS,IMAGES,CONFIGS dataLayer
    class WEBCAM,RTSP,YOUTUBE,OPENCV externalLayer
```

## 🔄 Complete Application Flow Diagram

```mermaid
flowchart TD
    START([User Opens Application]) --> INIT[Initialize Streamlit App]
    INIT --> PAGE_CONFIG[Set Page Configuration]
    PAGE_CONFIG --> LOAD_CONFIG[Load config.py Constants]
    LOAD_CONFIG --> SIDEBAR[Initialize Sidebar UI]
    
    SIDEBAR --> MODE_SELECT{Select Inference Mode}
    MODE_SELECT -->|📷 Image| IMAGE_MODE[Image Mode Selected]
    MODE_SELECT -->|🎬 Video| VIDEO_MODE[Video Mode Selected]
    
    IMAGE_MODE --> TASK_SELECT_IMG[Select Task Type]
    VIDEO_MODE --> TASK_SELECT_VID[Select Task Type]
    
    TASK_SELECT_IMG --> TASK_CHECK_IMG{Task Type?}
    TASK_SELECT_VID --> TASK_CHECK_VID{Task Type?}
    
    %% Image Task Branches
    TASK_CHECK_IMG -->|Detection| IMG_DETECT[Detection Task UI]
    TASK_CHECK_IMG -->|Segmentation| IMG_SEGMENT[Segmentation Task UI]
    TASK_CHECK_IMG -->|YOLO World| IMG_WORLD[World Text Prompt UI]
    TASK_CHECK_IMG -->|🚗 OIV7| IMG_OIV7[OIV7 Automotive Info UI]
    TASK_CHECK_IMG -->|Pose| IMG_POSE[Pose Estimation UI]
    TASK_CHECK_IMG -->|YOLOE| IMG_YOLOE[YOLOE Text-to-Seg UI]
    
    %% Video Task Branches
    TASK_CHECK_VID -->|Detection| VID_DETECT[Detection Task UI]
    TASK_CHECK_VID -->|Segmentation| VID_SEGMENT[Segmentation Task UI]
    TASK_CHECK_VID -->|YOLO World| VID_WORLD[World Text Prompt UI]
    TASK_CHECK_VID -->|🚗 OIV7| VID_OIV7[OIV7 Automotive Info UI]
    TASK_CHECK_VID -->|Pose| VID_POSE[Pose Estimation UI]
    TASK_CHECK_VID -->|YOLOE| VID_YOLOE[YOLOE Text-to-Seg UI]
    
    %% Model Selection
    IMG_DETECT --> MODEL_CAT_IMG[Get Model Catalog]
    IMG_SEGMENT --> MODEL_CAT_IMG
    IMG_WORLD --> MODEL_CAT_IMG
    IMG_OIV7 --> MODEL_CAT_IMG
    IMG_POSE --> MODEL_CAT_IMG
    IMG_YOLOE --> MODEL_CAT_IMG
    
    VID_DETECT --> MODEL_CAT_VID[Get Model Catalog]
    VID_SEGMENT --> MODEL_CAT_VID
    VID_WORLD --> MODEL_CAT_VID
    VID_OIV7 --> MODEL_CAT_VID
    VID_POSE --> MODEL_CAT_VID
    VID_YOLOE --> MODEL_CAT_VID
    
    MODEL_CAT_IMG --> MODEL_SELECT_IMG[User Selects Model]
    MODEL_CAT_VID --> MODEL_SELECT_VID[User Selects Model]
    
    MODEL_SELECT_IMG --> CONF_SLIDER_IMG[Confidence Slider]
    MODEL_SELECT_VID --> CONF_SLIDER_VID[Confidence Slider]
    
    CONF_SLIDER_IMG --> IMG_SERVICE[image_service.render()]
    CONF_SLIDER_VID --> VID_SERVICE[video_service.render()]
    
    %% Image Service Flow
    IMG_SERVICE --> IMG_MODEL_LOAD[Load Model for Task]
    IMG_MODEL_LOAD --> IMG_UPLOAD[File Upload Widget]
    IMG_UPLOAD --> IMG_VALIDATE{File Uploaded?}
    IMG_VALIDATE -->|No| IMG_UPLOAD
    IMG_VALIDATE -->|Yes| IMG_DISPLAY[Display Original Image]
    IMG_DISPLAY --> IMG_BUTTON[Detect Objects Button]
    IMG_BUTTON --> IMG_INFERENCE[Run Model Inference]
    IMG_INFERENCE --> IMG_RESULTS[Display Results & Metrics]
    IMG_RESULTS --> END_IMG[End Image Processing]
    
    %% Video Service Flow
    VID_SERVICE --> VID_MODEL_LOAD[Load Model for Task]
    VID_MODEL_LOAD --> VID_SOURCE_SELECT{Select Video Source}
    
    VID_SOURCE_SELECT -->|📁 Stored| VID_FILE[Select Video File]
    VID_SOURCE_SELECT -->|📷 Webcam| VID_WEBCAM[Initialize WebRTC]
    VID_SOURCE_SELECT -->|📡 RTSP| VID_RTSP[Enter RTSP URL]
    VID_SOURCE_SELECT -->|🌐 YouTube| VID_YOUTUBE[Enter YouTube URL]
    
    VID_FILE --> VID_SETTINGS[Advanced Settings]
    VID_WEBCAM --> VID_SETTINGS
    VID_RTSP --> VID_SETTINGS
    VID_YOUTUBE --> VID_SETTINGS
    
    VID_SETTINGS --> VID_TRACKING{Enable Tracking?}
    VID_TRACKING -->|Yes| VID_TRACKER[Select Tracker Type]
    VID_TRACKING -->|No| VID_SKIP[Skip Frames Setting]
    VID_TRACKER --> VID_SKIP
    
    VID_SKIP --> VID_START[Start Video Processing]
    VID_START --> VID_LOOP[Video Processing Loop]
    VID_LOOP --> VID_FRAME[Read Frame]
    VID_FRAME --> VID_SKIP_CHECK{Skip Frame?}
    VID_SKIP_CHECK -->|Yes| VID_DISPLAY_LAST[Display Last Frame]
    VID_SKIP_CHECK -->|No| VID_INFERENCE[Run Inference]
    
    VID_INFERENCE --> VID_TRACK_CHECK{Tracking Enabled?}
    VID_TRACK_CHECK -->|Yes| VID_TRACKING_PROC[Apply Tracking]
    VID_TRACK_CHECK -->|No| VID_ANNOTATE[Annotate Frame]
    VID_TRACKING_PROC --> VID_ANNOTATE
    
    VID_ANNOTATE --> VID_DISPLAY[Display Annotated Frame]
    VID_DISPLAY --> VID_METRICS[Update Live Metrics]
    VID_METRICS --> VID_CONTINUE{Continue Processing?}
    VID_CONTINUE -->|Yes| VID_LOOP
    VID_CONTINUE -->|No| VID_CLEANUP[Cleanup Resources]
    VID_DISPLAY_LAST --> VID_CONTINUE
    
    VID_CLEANUP --> END_VID[End Video Processing]
    
    %% Styling
    classDef startEnd fill:#4caf50,color:#fff
    classDef process fill:#2196f3,color:#fff
    classDef decision fill:#ff9800,color:#fff
    classDef service fill:#9c27b0,color:#fff
    classDef ui fill:#00bcd4,color:#fff
    
    class START,END_IMG,END_VID startEnd
    class INIT,PAGE_CONFIG,LOAD_CONFIG,IMG_MODEL_LOAD,VID_MODEL_LOAD,IMG_INFERENCE,VID_INFERENCE process
    class MODE_SELECT,TASK_CHECK_IMG,TASK_CHECK_VID,IMG_VALIDATE,VID_SOURCE_SELECT,VID_TRACKING,VID_TRACK_CHECK,VID_SKIP_CHECK,VID_CONTINUE decision
    class IMG_SERVICE,VID_SERVICE service
    class SIDEBAR,IMG_UPLOAD,VID_SETTINGS,MODEL_CAT_IMG,MODEL_CAT_VID ui
```

## 🧠 Model Loading & Management Flow

```mermaid
flowchart TD
    MODEL_REQUEST[Model Loading Request] --> TASK_CHECK{Check Task Type}
    
    TASK_CHECK -->|Detection| DET_MODELS[Detection Models Catalog]
    TASK_CHECK -->|Segmentation| SEG_MODELS[Segmentation Models Catalog]
    TASK_CHECK -->|YOLO World| WORLD_MODELS[World Models Catalog]
    TASK_CHECK -->|OIV7| OIV7_MODELS[OIV7 Models Catalog]
    TASK_CHECK -->|Pose| POSE_MODELS[Pose Models Catalog]
    TASK_CHECK -->|YOLOE| YOLOE_MODELS[YOLOE Models Catalog]
    
    DET_MODELS --> MODEL_TYPE{Determine Model Type}
    SEG_MODELS --> MODEL_TYPE
    WORLD_MODELS --> WORLD_SPECIAL[Special World Processing]
    OIV7_MODELS --> MODEL_TYPE
    POSE_MODELS --> MODEL_TYPE
    YOLOE_MODELS --> YOLOE_SPECIAL[Special YOLOE Processing]
    
    MODEL_TYPE -->|Ultralytics| ULTRA_CHECK[Check Session Cache]
    MODEL_TYPE -->|YOLOv4| YV4_CHECK[Check YOLOv4 Cache]
    MODEL_TYPE -->|RT-DETR| ULTRA_CHECK
    
    WORLD_SPECIAL --> WORLD_LOAD[Load World Model]
    WORLD_LOAD --> WORLD_CLASSES[Set Custom Classes]
    WORLD_CLASSES --> WORLD_CACHE[Cache World Model]
    WORLD_CACHE --> RETURN_WORLD[Return World Model]
    
    YOLOE_SPECIAL --> YOLOE_LOAD[Load YOLOE Model]
    YOLOE_LOAD --> YOLOE_CLASSES[Set Custom Classes]
    YOLOE_CLASSES --> YOLOE_CACHE[Cache YOLOE Model]
    YOLOE_CACHE --> RETURN_YOLOE[Return YOLOE Model]
    
    ULTRA_CHECK -->|Cached| RETURN_CACHED[Return Cached Model]
    ULTRA_CHECK -->|Not Cached| ULTRA_LOAD[Load Ultralytics Model]
    
    YV4_CHECK -->|Cached| RETURN_YV4_CACHED[Return Cached YOLOv4]
    YV4_CHECK -->|Not Cached| YV4_LOAD[Load YOLOv4 Model]
    
    ULTRA_LOAD --> ULTRA_INIT[YOLO(model_path)]
    ULTRA_INIT --> ULTRA_CACHE[Cache in Session State]
    ULTRA_CACHE --> RETURN_ULTRA[Return Ultralytics Model]
    
    YV4_LOAD --> YV4_INIT[YOLOv4Detector(weights, config)]
    YV4_INIT --> YV4_SETUP[Setup OpenCV DNN]
    YV4_SETUP --> YV4_CACHE[Cache YOLOv4 Detector]
    YV4_CACHE --> RETURN_YV4[Return YOLOv4 Model]
    
    RETURN_CACHED --> MODEL_READY[Model Ready for Inference]
    RETURN_ULTRA --> MODEL_READY
    RETURN_YV4 --> MODEL_READY
    RETURN_YV4_CACHED --> MODEL_READY
    RETURN_WORLD --> MODEL_READY
    RETURN_YOLOE --> MODEL_READY
    
    MODEL_READY --> INFERENCE_READY[Ready for Inference Processing]
    
    %% Error Handling
    ULTRA_LOAD -->|Error| LOAD_ERROR[Model Loading Error]
    YV4_LOAD -->|Error| LOAD_ERROR
    WORLD_LOAD -->|Error| LOAD_ERROR
    YOLOE_LOAD -->|Error| LOAD_ERROR
    
    LOAD_ERROR --> ERROR_HANDLER[Error Handler]
    ERROR_HANDLER --> FALLBACK_MODEL[Try Fallback Model]
    FALLBACK_MODEL --> USER_NOTIFICATION[Notify User]
    USER_NOTIFICATION --> MODEL_SELECT[User Selects Alternative]
    MODEL_SELECT --> MODEL_REQUEST
    
    %% Styling
    classDef cache fill:#4caf50,color:#fff
    classDef loading fill:#2196f3,color:#fff
    classDef error fill:#f44336,color:#fff
    classDef special fill:#9c27b0,color:#fff
    
    class ULTRA_CACHE,YV4_CACHE,WORLD_CACHE,YOLOE_CACHE,RETURN_CACHED,RETURN_YV4_CACHED cache
    class ULTRA_LOAD,YV4_LOAD,WORLD_LOAD,YOLOE_LOAD,ULTRA_INIT,YV4_INIT loading
    class LOAD_ERROR,ERROR_HANDLER,FALLBACK_MODEL error
    class WORLD_SPECIAL,YOLOE_SPECIAL,WORLD_CLASSES,YOLOE_CLASSES special
```

## 🎬 Video Processing Pipeline

```mermaid
flowchart TD
    VIDEO_START[Start Video Processing] --> SOURCE_INIT{Initialize Video Source}
    
    SOURCE_INIT -->|📁 File| FILE_INIT[cv2.VideoCapture(file_path)]
    SOURCE_INIT -->|📷 Webcam| WEBCAM_INIT[WebRTC Setup]
    SOURCE_INIT -->|📡 RTSP| RTSP_INIT[cv2.VideoCapture(rtsp_url)]
    SOURCE_INIT -->|🌐 YouTube| YOUTUBE_INIT[yt-dlp URL Extraction]
    
    FILE_INIT --> COMMON_SETUP[Common Video Setup]
    WEBCAM_INIT --> WEBRTC_LOOP[WebRTC Processing Loop]
    RTSP_INIT --> COMMON_SETUP
    YOUTUBE_INIT --> YOUTUBE_EXTRACT[Extract Stream URL]
    YOUTUBE_EXTRACT --> YOUTUBE_CAP[cv2.VideoCapture(stream_url)]
    YOUTUBE_CAP --> COMMON_SETUP
    
    COMMON_SETUP --> TRACKING_SETUP{Setup Tracking?}
    TRACKING_SETUP -->|Yes| INIT_TRACKER[Initialize ByteTrack/BoTSORT]
    TRACKING_SETUP -->|No| METRICS_INIT[Initialize Live Metrics]
    INIT_TRACKER --> METRICS_INIT
    
    METRICS_INIT --> VIDEO_LOOP[Main Video Processing Loop]
    WEBRTC_LOOP --> WEBRTC_FRAME[Process WebRTC Frame]
    WEBRTC_FRAME --> WEBRTC_INFERENCE[WebRTC Inference]
    WEBRTC_INFERENCE --> WEBRTC_DISPLAY[Display WebRTC Result]
    WEBRTC_DISPLAY --> WEBRTC_CONTINUE{Continue WebRTC?}
    WEBRTC_CONTINUE -->|Yes| WEBRTC_LOOP
    WEBRTC_CONTINUE -->|No| VIDEO_END[End Video Processing]
    
    VIDEO_LOOP --> READ_FRAME[vid_cap.read()]
    READ_FRAME --> FRAME_CHECK{Frame Read Success?}
    FRAME_CHECK -->|No| VIDEO_END
    FRAME_CHECK -->|Yes| FRAME_COUNTER[Increment Frame Counter]
    
    FRAME_COUNTER --> SKIP_CHECK{Skip Frame Check}
    SKIP_CHECK -->|Skip| DISPLAY_LAST[Display Last Frame]
    SKIP_CHECK -->|Process| FRAME_PROCESS[Process Current Frame]
    
    DISPLAY_LAST --> METRICS_UPDATE[Update Metrics]
    FRAME_PROCESS --> MODEL_INFERENCE[Run Model Inference]
    
    MODEL_INFERENCE --> MODEL_TYPE_CHECK{Model Type?}
    MODEL_TYPE_CHECK -->|Ultralytics| ULTRA_INFERENCE[Ultralytics Inference]
    MODEL_TYPE_CHECK -->|YOLOv4| YV4_INFERENCE[YOLOv4 OpenCV Inference]
    
    ULTRA_INFERENCE --> ULTRA_RESULTS[Extract Ultralytics Results]
    YV4_INFERENCE --> YV4_RESULTS[Extract YOLOv4 Results]
    
    ULTRA_RESULTS --> TRACKING_CHECK{Tracking Enabled?}
    YV4_RESULTS --> TRACKING_CHECK
    
    TRACKING_CHECK -->|Yes| APPLY_TRACKING[Apply Object Tracking]
    TRACKING_CHECK -->|No| ANNOTATION[Annotate Frame]
    
    APPLY_TRACKING --> TRACKER_TYPE{Tracker Type?}
    TRACKER_TYPE -->|ByteTrack| BYTETRACK[Apply ByteTrack]
    TRACKER_TYPE -->|BoTSORT| BOTSORT[Apply BoTSORT]
    
    BYTETRACK --> UPDATE_TRACKS[Update Track IDs]
    BOTSORT --> UPDATE_TRACKS
    UPDATE_TRACKS --> TRACK_ANNOTATION[Annotate with Track IDs]
    TRACK_ANNOTATION --> TRACK_METRICS[Update Tracking Metrics]
    TRACK_METRICS --> DISPLAY_FRAME[Display Annotated Frame]
    
    ANNOTATION --> DISPLAY_FRAME
    DISPLAY_FRAME --> FPS_CALC[Calculate FPS]
    FPS_CALC --> METRICS_UPDATE
    
    METRICS_UPDATE --> PERFORMANCE_CHECK{Performance OK?}
    PERFORMANCE_CHECK -->|Yes| CONTINUE_CHECK{Continue Processing?}
    PERFORMANCE_CHECK -->|No| OPTIMIZE[Apply Optimizations]
    OPTIMIZE --> CONTINUE_CHECK
    
    CONTINUE_CHECK -->|Yes| VIDEO_LOOP
    CONTINUE_CHECK -->|No| CLEANUP[Cleanup Resources]
    
    CLEANUP --> RELEASE_CAP[Release VideoCapture]
    RELEASE_CAP --> CLEAR_CACHE[Clear Frame Cache]
    CLEAR_CACHE --> VIDEO_END
    
    %% Error Handling
    READ_FRAME -->|Error| STREAM_ERROR[Stream Error Handler]
    MODEL_INFERENCE -->|Error| INFERENCE_ERROR[Inference Error Handler]
    APPLY_TRACKING -->|Error| TRACKING_ERROR[Tracking Error Handler]
    
    STREAM_ERROR --> RECONNECT{Attempt Reconnect?}
    RECONNECT -->|Yes| SOURCE_INIT
    RECONNECT -->|No| VIDEO_END
    
    INFERENCE_ERROR --> FALLBACK_INFERENCE[Fallback Inference]
    FALLBACK_INFERENCE --> ANNOTATION
    
    TRACKING_ERROR --> DISABLE_TRACKING[Disable Tracking]
    DISABLE_TRACKING --> ANNOTATION
    
    %% Styling
    classDef source fill:#4caf50,color:#fff
    classDef processing fill:#2196f3,color:#fff
    classDef tracking fill:#9c27b0,color:#fff
    classDef error fill:#f44336,color:#fff
    classDef metrics fill:#ff9800,color:#fff
    
    class FILE_INIT,WEBCAM_INIT,RTSP_INIT,YOUTUBE_INIT source
    class FRAME_PROCESS,MODEL_INFERENCE,ULTRA_INFERENCE,YV4_INFERENCE processing
    class INIT_TRACKER,APPLY_TRACKING,BYTETRACK,BOTSORT,UPDATE_TRACKS tracking
    class STREAM_ERROR,INFERENCE_ERROR,TRACKING_ERROR error
    class METRICS_INIT,METRICS_UPDATE,FPS_CALC,TRACK_METRICS metrics
```

## 🔍 Inference Processing Pipeline

```mermaid
flowchart TD
    INFERENCE_START[Start Inference] --> INPUT_PREP[Prepare Input Data]
    INPUT_PREP --> MODEL_CHECK{Check Model Type}
    
    %% Ultralytics YOLO Path
    MODEL_CHECK -->|Ultralytics| ULTRA_INFERENCE[Ultralytics YOLO Inference]
    ULTRA_INFERENCE --> ULTRA_FORWARD[model(input, conf=confidence)]
    ULTRA_FORWARD --> ULTRA_RESULTS[Extract Results Object]
    ULTRA_RESULTS --> ULTRA_BOXES[Extract Bounding Boxes]
    ULTRA_BOXES --> ULTRA_CLASSES[Extract Class Names]
    ULTRA_CLASSES --> ULTRA_CONF[Extract Confidence Scores]
    ULTRA_CONF --> ULTRA_PLOT[Generate Annotated Image]
    ULTRA_PLOT --> ULTRA_METRICS[Calculate Detection Metrics]
    
    %% YOLOv4 OpenCV Path
    MODEL_CHECK -->|YOLOv4| YV4_INFERENCE[YOLOv4 OpenCV Inference]
    YV4_INFERENCE --> YV4_PREPROCESS[Preprocess Image]
    YV4_PREPROCESS --> YV4_BLOB[Create Blob from Image]
    YV4_BLOB --> YV4_FORWARD[net.forward()]
    YV4_FORWARD --> YV4_POSTPROCESS[Post-process Outputs]
    YV4_POSTPROCESS --> YV4_NMS[Apply Non-Max Suppression]
    YV4_NMS --> YV4_BOXES[Extract Final Boxes]
    YV4_BOXES --> YV4_DRAW[Draw Bounding Boxes]
    YV4_DRAW --> YV4_METRICS[Calculate Detection Metrics]
    
    %% YOLO World Special Path
    MODEL_CHECK -->|YOLO World| WORLD_INFERENCE[YOLO World Inference]
    WORLD_INFERENCE --> WORLD_CLASSES[Set Custom Classes]
    WORLD_CLASSES --> WORLD_FORWARD[model(input, conf=confidence)]
    WORLD_FORWARD --> WORLD_RESULTS[Extract World Results]
    WORLD_RESULTS --> WORLD_MAPPING[Map to Custom Classes]
    WORLD_MAPPING --> WORLD_PLOT[Generate Annotated Image]
    WORLD_PLOT --> WORLD_METRICS[Calculate Detection Metrics]
    
    %% OIV7 Automotive Path
    MODEL_CHECK -->|OIV7| OIV7_INFERENCE[OIV7 Automotive Inference]
    OIV7_INFERENCE --> OIV7_FORWARD[model(input, conf=confidence)]
    OIV7_FORWARD --> OIV7_RESULTS[Extract OIV7 Results]
    OIV7_RESULTS --> OIV7_FILTER[Filter Automotive Classes]
    OIV7_FILTER --> OIV7_ENHANCE[Enhance Auto Detection]
    OIV7_ENHANCE --> OIV7_PLOT[Generate Annotated Image]
    OIV7_PLOT --> OIV7_METRICS[Calculate Detection Metrics]
    
    %% Convergence Point
    ULTRA_METRICS --> RESULTS_PROCESS[Process All Results]
    YV4_METRICS --> RESULTS_PROCESS
    WORLD_METRICS --> RESULTS_PROCESS
    OIV7_METRICS --> RESULTS_PROCESS
    
    RESULTS_PROCESS --> COUNT_OBJECTS[Count Detected Objects]
    COUNT_OBJECTS --> CLASS_DISTRIBUTION[Calculate Class Distribution]
    CLASS_DISTRIBUTION --> CONFIDENCE_STATS[Calculate Confidence Statistics]
    CONFIDENCE_STATS --> BBOX_ANALYSIS[Analyze Bounding Box Sizes]
    BBOX_ANALYSIS --> PERFORMANCE_METRICS[Calculate Performance Metrics]
    
    PERFORMANCE_METRICS --> TRACKING_CHECK{Tracking Required?}
    TRACKING_CHECK -->|Yes| TRACKING_PREP[Prepare for Tracking]
    TRACKING_CHECK -->|No| DISPLAY_PREP[Prepare for Display]
    
    TRACKING_PREP --> DETECTION_FORMAT[Format Detections for Tracking]
    DETECTION_FORMAT --> TRACKER_INPUT[Send to Tracker]
    TRACKER_INPUT --> TRACKING_ALGORITHM[Apply Tracking Algorithm]
    TRACKING_ALGORITHM --> TRACK_ASSIGNMENT[Assign Track IDs]
    TRACK_ASSIGNMENT --> TRACK_ANNOTATION[Annotate with Track IDs]
    TRACK_ANNOTATION --> TRACK_METRICS[Update Tracking Metrics]
    TRACK_METRICS --> DISPLAY_PREP
    
    DISPLAY_PREP --> FINAL_ANNOTATION[Final Frame Annotation]
    FINAL_ANNOTATION --> QUALITY_CHECK[Check Annotation Quality]
    QUALITY_CHECK --> DISPLAY_READY[Ready for Display]
    
    DISPLAY_READY --> RESULTS_OUTPUT[Output Results]
    RESULTS_OUTPUT --> INFERENCE_END[End Inference]
    
    %% Error Handling
    ULTRA_FORWARD -->|Error| ULTRA_ERROR[Ultralytics Error]
    YV4_FORWARD -->|Error| YV4_ERROR[YOLOv4 Error]
    WORLD_FORWARD -->|Error| WORLD_ERROR[World Error]
    OIV7_FORWARD -->|Error| OIV7_ERROR[OIV7 Error]
    
    ULTRA_ERROR --> ERROR_HANDLER[Centralized Error Handler]
    YV4_ERROR --> ERROR_HANDLER
    WORLD_ERROR --> ERROR_HANDLER
    OIV7_ERROR --> ERROR_HANDLER
    
    ERROR_HANDLER --> ERROR_RECOVERY[Attempt Error Recovery]
    ERROR_RECOVERY --> FALLBACK_INFERENCE[Fallback Inference Strategy]
    FALLBACK_INFERENCE --> FALLBACK_RESULTS[Generate Fallback Results]
    FALLBACK_RESULTS --> DISPLAY_PREP
    
    %% Styling
    classDef ultralytics fill:#4caf50,color:#fff
    classDef yolov4 fill:#2196f3,color:#fff
    classDef world fill:#9c27b0,color:#fff
    classDef oiv7 fill:#ff9800,color:#fff
    classDef tracking fill:#00bcd4,color:#fff
    classDef error fill:#f44336,color:#fff
    classDef metrics fill:#795548,color:#fff
    
    class ULTRA_INFERENCE,ULTRA_FORWARD,ULTRA_RESULTS,ULTRA_BOXES,ULTRA_CLASSES,ULTRA_CONF,ULTRA_PLOT,ULTRA_METRICS ultralytics
    class YV4_INFERENCE,YV4_PREPROCESS,YV4_BLOB,YV4_FORWARD,YV4_POSTPROCESS,YV4_NMS,YV4_BOXES,YV4_DRAW,YV4_METRICS yolov4
    class WORLD_INFERENCE,WORLD_CLASSES,WORLD_FORWARD,WORLD_RESULTS,WORLD_MAPPING,WORLD_PLOT,WORLD_METRICS world
    class OIV7_INFERENCE,OIV7_FORWARD,OIV7_RESULTS,OIV7_FILTER,OIV7_ENHANCE,OIV7_PLOT,OIV7_METRICS oiv7
    class TRACKING_PREP,DETECTION_FORMAT,TRACKER_INPUT,TRACKING_ALGORITHM,TRACK_ASSIGNMENT,TRACK_ANNOTATION,TRACK_METRICS tracking
    class ULTRA_ERROR,YV4_ERROR,WORLD_ERROR,OIV7_ERROR,ERROR_HANDLER,ERROR_RECOVERY,FALLBACK_INFERENCE error
    class COUNT_OBJECTS,CLASS_DISTRIBUTION,CONFIDENCE_STATS,BBOX_ANALYSIS,PERFORMANCE_METRICS metrics
```

## 🎯 Task-Specific Processing Flows

```mermaid
flowchart TD
    TASK_START[Task Processing Start] --> TASK_TYPE{Determine Task Type}
    
    %% Detection Task Flow
    TASK_TYPE -->|Detection| DET_SETUP[Detection Task Setup]
    DET_SETUP --> DET_MODEL[Load Detection Model]
    DET_MODEL --> DET_INFERENCE[Standard Detection Inference]
    DET_INFERENCE --> DET_BOXES[Extract Bounding Boxes]
    DET_BOXES --> DET_CLASSES[Map Class Names]
    DET_CLASSES --> DET_CONF[Filter by Confidence]
    DET_CONF --> DET_NMS[Apply NMS]
    DET_NMS --> DET_DISPLAY[Display Detection Results]
    
    %% Segmentation Task Flow
    TASK_TYPE -->|Segmentation| SEG_SETUP[Segmentation Task Setup]
    SEG_SETUP --> SEG_MODEL[Load Segmentation Model]
    SEG_MODEL --> SEG_INFERENCE[Segmentation Inference]
    SEG_INFERENCE --> SEG_MASKS[Extract Segmentation Masks]
    SEG_MASKS --> SEG_BOXES[Extract Bounding Boxes]
    SEG_BOXES --> SEG_OVERLAY[Create Mask Overlay]
    SEG_OVERLAY --> SEG_DISPLAY[Display Segmentation Results]
    
    %% YOLO World Task Flow
    TASK_TYPE -->|YOLO World| WORLD_SETUP[YOLO World Task Setup]
    WORLD_SETUP --> WORLD_PROMPT[Display Text Prompt UI]
    WORLD_PROMPT --> WORLD_PRESETS[Show Automotive Presets]
    WORLD_PRESETS --> WORLD_INPUT[Collect User Input]
    WORLD_INPUT --> WORLD_VALIDATE{Validate Classes?}
    WORLD_VALIDATE -->|Invalid| WORLD_ERROR_MSG[Show Error Message]
    WORLD_ERROR_MSG --> WORLD_INPUT
    WORLD_VALIDATE -->|Valid| WORLD_MODEL[Load YOLO World Model]
    WORLD_MODEL --> WORLD_SET_CLASSES[Set Custom Classes]
    WORLD_SET_CLASSES --> WORLD_INFERENCE[Zero-Shot Inference]
    WORLD_INFERENCE --> WORLD_CUSTOM[Map to Custom Classes]
    WORLD_CUSTOM --> WORLD_DISPLAY[Display World Results]
    
    %% OIV7 Automotive Task Flow
    TASK_TYPE -->|🚗 OIV7| OIV7_SETUP[OIV7 Automotive Setup]
    OIV7_SETUP --> OIV7_INFO[Display Automotive Info Panel]
    OIV7_INFO --> OIV7_CLASSES[Show 600 Class Categories]
    OIV7_CLASSES --> OIV7_TIPS[Display Usage Tips]
    OIV7_TIPS --> OIV7_MODEL[Load YOLOv8-OIV7 Model]
    OIV7_MODEL --> OIV7_INFERENCE[OIV7 Inference (600 classes)]
    OIV7_INFERENCE --> OIV7_AUTO_FILTER[Filter Automotive Classes]
    OIV7_AUTO_FILTER --> OIV7_OPTIMIZE[Optimize for Auto Parts]
    OIV7_OPTIMIZE --> OIV7_DISPLAY[Display Automotive Results]
    
    %% Pose Estimation Task Flow
    TASK_TYPE -->|Pose| POSE_SETUP[Pose Estimation Setup]
    POSE_SETUP --> POSE_MODEL[Load Pose Model]
    POSE_MODEL --> POSE_INFERENCE[Pose Inference]
    POSE_INFERENCE --> POSE_KEYPOINTS[Extract Keypoints]
    POSE_KEYPOINTS --> POSE_SKELETON[Draw Skeleton]
    POSE_SKELETON --> POSE_CONFIDENCE[Filter by Keypoint Confidence]
    POSE_CONFIDENCE --> POSE_DISPLAY[Display Pose Results]
    
    %% YOLOE Task Flow
    TASK_TYPE -->|YOLOE| YOLOE_SETUP[YOLOE Task Setup]
    YOLOE_SETUP --> YOLOE_PROMPT[Display Text-to-Seg UI]
    YOLOE_PROMPT --> YOLOE_INPUT[Collect Segmentation Prompt]
    YOLOE_INPUT --> YOLOE_VALIDATE{Validate Prompt?}
    YOLOE_VALIDATE -->|Invalid| YOLOE_ERROR_MSG[Show Error Message]
    YOLOE_ERROR_MSG --> YOLOE_INPUT
    YOLOE_VALIDATE -->|Valid| YOLOE_MODEL[Load YOLOE Model]
    YOLOE_MODEL --> YOLOE_SET_PROMPT[Set Text Prompt]
    YOLOE_SET_PROMPT --> YOLOE_INFERENCE[Text-to-Segmentation Inference]
    YOLOE_INFERENCE --> YOLOE_MASKS[Extract Segmentation Masks]
    YOLOE_MASKS --> YOLOE_TEXT_MAP[Map to Text Descriptions]
    YOLOE_TEXT_MAP --> YOLOE_DISPLAY[Display YOLOE Results]
    
    %% Convergence to Common Processing
    DET_DISPLAY --> COMMON_POST[Common Post-Processing]
    SEG_DISPLAY --> COMMON_POST
    WORLD_DISPLAY --> COMMON_POST
    OIV7_DISPLAY --> COMMON_POST
    POSE_DISPLAY --> COMMON_POST
    YOLOE_DISPLAY --> COMMON_POST
    
    COMMON_POST --> METRICS_CALC[Calculate Metrics]
    METRICS_CALC --> RESULTS_TABLE[Generate Results Table]
    RESULTS_TABLE --> PERFORMANCE_STATS[Performance Statistics]
    PERFORMANCE_STATS --> EXPORT_OPTIONS[Export Options]
    EXPORT_OPTIONS --> TASK_COMPLETE[Task Processing Complete]
    
    %% Error Handling for All Tasks
    DET_INFERENCE -->|Error| TASK_ERROR[Task Error Handler]
    SEG_INFERENCE -->|Error| TASK_ERROR
    WORLD_INFERENCE -->|Error| TASK_ERROR
    OIV7_INFERENCE -->|Error| TASK_ERROR
    POSE_INFERENCE -->|Error| TASK_ERROR
    YOLOE_INFERENCE -->|Error| TASK_ERROR
    
    TASK_ERROR --> ERROR_ANALYSIS[Analyze Error Type]
    ERROR_ANALYSIS --> ERROR_RECOVERY[Attempt Recovery]
    ERROR_RECOVERY --> FALLBACK_TASK[Fallback Task Processing]
    FALLBACK_TASK --> COMMON_POST
    
    %% Styling
    classDef detection fill:#4caf50,color:#fff
    classDef segmentation fill:#2196f3,color:#fff
    classDef world fill:#9c27b0,color:#fff
    classDef oiv7 fill:#ff9800,color:#fff
    classDef pose fill:#00bcd4,color:#fff
    classDef yoloe fill:#795548,color:#fff
    classDef common fill:#607d8b,color:#fff
    classDef error fill:#f44336,color:#fff
    
    class DET_SETUP,DET_MODEL,DET_INFERENCE,DET_BOXES,DET_CLASSES,DET_CONF,DET_NMS,DET_DISPLAY detection
    class SEG_SETUP,SEG_MODEL,SEG_INFERENCE,SEG_MASKS,SEG_BOXES,SEG_OVERLAY,SEG_DISPLAY segmentation
    class WORLD_SETUP,WORLD_PROMPT,WORLD_PRESETS,WORLD_INPUT,WORLD_MODEL,WORLD_SET_CLASSES,WORLD_INFERENCE,WORLD_CUSTOM,WORLD_DISPLAY world
    class OIV7_SETUP,OIV7_INFO,OIV7_CLASSES,OIV7_TIPS,OIV7_MODEL,OIV7_INFERENCE,OIV7_AUTO_FILTER,OIV7_OPTIMIZE,OIV7_DISPLAY oiv7
    class POSE_SETUP,POSE_MODEL,POSE_INFERENCE,POSE_KEYPOINTS,POSE_SKELETON,POSE_CONFIDENCE,POSE_DISPLAY pose
    class YOLOE_SETUP,YOLOE_PROMPT,YOLOE_INPUT,YOLOE_MODEL,YOLOE_SET_PROMPT,YOLOE_INFERENCE,YOLOE_MASKS,YOLOE_TEXT_MAP,YOLOE_DISPLAY yoloe
    class COMMON_POST,METRICS_CALC,RESULTS_TABLE,PERFORMANCE_STATS,EXPORT_OPTIONS common
    class TASK_ERROR,ERROR_ANALYSIS,ERROR_RECOVERY,FALLBACK_TASK error
```

## 📊 Data Flow & State Management

```mermaid
flowchart TD
    APP_STATE[Application State] --> SESSION_STATE[Streamlit Session State]
    SESSION_STATE --> MODEL_CACHE[Model Cache]
    SESSION_STATE --> UI_STATE[UI Widget State]
    SESSION_STATE --> PROCESSING_STATE[Processing State]
    
    %% Model Cache Management
    MODEL_CACHE --> ULTRA_MODELS[Ultralytics Models Cache]
    MODEL_CACHE --> YV4_MODELS[YOLOv4 Models Cache]
    MODEL_CACHE --> WORLD_MODELS[World Models Cache]
    MODEL_CACHE --> OIV7_MODELS[OIV7 Models Cache]
    
    ULTRA_MODELS --> ULTRA_INSTANCES[Model Instances]
    YV4_MODELS --> YV4_INSTANCES[YOLOv4Detector Instances]
    WORLD_MODELS --> WORLD_INSTANCES[World Model + Classes]
    OIV7_MODELS --> OIV7_INSTANCES[OIV7 Model Instances]
    
    %% UI State Management
    UI_STATE --> MODE_STATE[Inference Mode State]
    UI_STATE --> TASK_STATE[Task Selection State]
    UI_STATE --> MODEL_STATE[Model Selection State]
    UI_STATE --> CONF_STATE[Confidence Slider State]
    UI_STATE --> ADVANCED_STATE[Advanced Settings State]
    
    MODE_STATE --> MODE_PERSISTENCE[Mode Persistence]
    TASK_STATE --> CATALOG_UPDATE[Dynamic Catalog Update]
    MODEL_STATE --> MODEL_LOADING[Trigger Model Loading]
    CONF_STATE --> INFERENCE_PARAMS[Inference Parameters]
    ADVANCED_STATE --> PROCESSING_PARAMS[Processing Parameters]
    
    %% Processing State Management
    PROCESSING_STATE --> VIDEO_STATE[Video Processing State]
    PROCESSING_STATE --> IMAGE_STATE[Image Processing State]
    PROCESSING_STATE --> METRICS_STATE[Metrics State]
    
    VIDEO_STATE --> STREAM_STATUS[Stream Status]
    VIDEO_STATE --> FRAME_BUFFER[Frame Buffer]
    VIDEO_STATE --> TRACKING_DATA[Tracking Data]
    
    IMAGE_STATE --> UPLOAD_STATUS[Upload Status]
    IMAGE_STATE --> RESULTS_CACHE[Results Cache]
    
    METRICS_STATE --> LIVE_METRICS[Live Performance Metrics]
    METRICS_STATE --> DETECTION_STATS[Detection Statistics]
    METRICS_STATE --> TRACKING_STATS[Tracking Statistics]
    
    %% Data Flow Paths
    USER_INPUT[User Input] --> UI_UPDATES[UI State Updates]
    UI_UPDATES --> CONFIG_CHANGES[Configuration Changes]
    CONFIG_CHANGES --> MODEL_REQUESTS[Model Loading Requests]
    MODEL_REQUESTS --> CACHE_OPERATIONS[Cache Operations]
    
    CACHE_OPERATIONS --> MODEL_READY[Models Ready]
    MODEL_READY --> INFERENCE_PIPELINE[Inference Pipeline]
    INFERENCE_PIPELINE --> RESULTS_PROCESSING[Results Processing]
    RESULTS_PROCESSING --> UI_DISPLAY[UI Display Updates]
    UI_DISPLAY --> STATE_UPDATES[State Updates]
    
    %% Configuration Flow
    CONFIG_FILE[config.py] --> STATIC_CONFIG[Static Configuration]
    STATIC_CONFIG --> APP_CONSTANTS[Application Constants]
    STATIC_CONFIG --> MODEL_CATALOGS[Model Catalogs]
    STATIC_CONFIG --> DEFAULT_VALUES[Default Values]
    
    APP_CONSTANTS --> UI_INITIALIZATION[UI Initialization]
    MODEL_CATALOGS --> DYNAMIC_UI[Dynamic UI Generation]
    DEFAULT_VALUES --> INITIAL_STATE[Initial State Setup]
    
    %% Error State Management
    ERROR_EVENTS[Error Events] --> ERROR_STATE[Error State]
    ERROR_STATE --> ERROR_DISPLAY[Error Display]
    ERROR_STATE --> RECOVERY_STATE[Recovery State]
    RECOVERY_STATE --> FALLBACK_CONFIG[Fallback Configuration]
    FALLBACK_CONFIG --> RECOVERY_ACTIONS[Recovery Actions]
    
    %% Performance State
    PERFORMANCE_MONITORING[Performance Monitoring] --> PERF_METRICS[Performance Metrics]
    PERF_METRICS --> OPTIMIZATION_TRIGGERS[Optimization Triggers]
    OPTIMIZATION_TRIGGERS --> ADAPTIVE_CONFIG[Adaptive Configuration]
    ADAPTIVE_CONFIG --> PERFORMANCE_TUNING[Performance Tuning]
    
    %% Memory Management
    MEMORY_MONITOR[Memory Monitor] --> CACHE_SIZE[Cache Size Monitoring]
    CACHE_SIZE --> CACHE_CLEANUP[Cache Cleanup Triggers]
    CACHE_CLEANUP --> MEMORY_OPTIMIZATION[Memory Optimization]
    MEMORY_OPTIMIZATION --> RESOURCE_MANAGEMENT[Resource Management]
    
    %% Styling
    classDef state fill:#4caf50,color:#fff
    classDef cache fill:#2196f3,color:#fff
    classDef ui fill:#9c27b0,color:#fff
    classDef processing fill:#ff9800,color:#fff
    classDef config fill:#00bcd4,color:#fff
    classDef error fill:#f44336,color:#fff
    classDef performance fill:#795548,color:#fff
    
    class SESSION_STATE,UI_STATE,PROCESSING_STATE,VIDEO_STATE,IMAGE_STATE,METRICS_STATE state
    class MODEL_CACHE,ULTRA_MODELS,YV4_MODELS,WORLD_MODELS,OIV7_MODELS,RESULTS_CACHE cache
    class MODE_STATE,TASK_STATE,MODEL_STATE,CONF_STATE,ADVANCED_STATE,UI_UPDATES,UI_DISPLAY ui
    class INFERENCE_PIPELINE,RESULTS_PROCESSING,STREAM_STATUS,FRAME_BUFFER,TRACKING_DATA processing
    class CONFIG_FILE,STATIC_CONFIG,APP_CONSTANTS,MODEL_CATALOGS,DEFAULT_VALUES config
    class ERROR_EVENTS,ERROR_STATE,ERROR_DISPLAY,RECOVERY_STATE,FALLBACK_CONFIG error
    class PERFORMANCE_MONITORING,PERF_METRICS,OPTIMIZATION_TRIGGERS,ADAPTIVE_CONFIG performance
```

## 🚀 Deployment & Integration Architecture

```mermaid
flowchart TD
    DEPLOYMENT[Application Deployment] --> ENV_SETUP[Environment Setup]
    ENV_SETUP --> DEPENDENCY_INSTALL[Install Dependencies]
    DEPENDENCY_INSTALL --> MODEL_DOWNLOAD[Download Model Weights]
    MODEL_DOWNLOAD --> CONFIG_SETUP[Configuration Setup]
    CONFIG_SETUP --> APP_LAUNCH[Launch Application]
    
    %% Environment Configurations
    ENV_SETUP --> DEV_ENV[Development Environment]
    ENV_SETUP --> PROD_ENV[Production Environment]
    ENV_SETUP --> DOCKER_ENV[Docker Environment]
    ENV_SETUP --> CLOUD_ENV[Cloud Environment]
    
    DEV_ENV --> LOCAL_SETUP[Local Development Setup]
    PROD_ENV --> SERVER_SETUP[Server Production Setup]
    DOCKER_ENV --> CONTAINER_SETUP[Container Setup]
    CLOUD_ENV --> CLOUD_SETUP[Cloud Platform Setup]
    
    %% Dependency Management
    DEPENDENCY_INSTALL --> PYTHON_DEPS[Python Dependencies]
    DEPENDENCY_INSTALL --> SYSTEM_DEPS[System Dependencies]
    DEPENDENCY_INSTALL --> GPU_DEPS[GPU Dependencies]
    
    PYTHON_DEPS --> ULTRALYTICS[Ultralytics YOLO]
    PYTHON_DEPS --> STREAMLIT[Streamlit Framework]
    PYTHON_DEPS --> OPENCV[OpenCV]
    PYTHON_DEPS --> TORCH[PyTorch]
    PYTHON_DEPS --> ADDITIONAL[Additional Libraries]
    
    SYSTEM_DEPS --> FFMPEG[FFmpeg for Video]
    SYSTEM_DEPS --> CUDA[CUDA Toolkit]
    
    GPU_DEPS --> CUDA_SETUP[CUDA Setup]
    GPU_DEPS --> TENSORRT[TensorRT Optimization]
    
    %% Model Management
    MODEL_DOWNLOAD --> YOLO_WEIGHTS[YOLO Model Weights]
    MODEL_DOWNLOAD --> CUSTOM_WEIGHTS[Custom Model Weights]
    MODEL_DOWNLOAD --> CACHE_SETUP[Model Cache Setup]
    
    YOLO_WEIGHTS --> AUTO_DOWNLOAD[Automatic Download]
    CUSTOM_WEIGHTS --> MANUAL_SETUP[Manual Weight Setup]
    CACHE_SETUP --> CACHE_DIR[Cache Directory Setup]
    
    %% Configuration Management
    CONFIG_SETUP --> ENV_VARS[Environment Variables]
    CONFIG_SETUP --> CONFIG_FILES[Configuration Files]
    CONFIG_SETUP --> SECRETS[Secrets Management]
    
    ENV_VARS --> DEV_VARS[Development Variables]
    ENV_VARS --> PROD_VARS[Production Variables]
    CONFIG_FILES --> APP_CONFIG[Application Config]
    CONFIG_FILES --> MODEL_CONFIG[Model Configuration]
    SECRETS --> API_KEYS[API Keys]
    SECRETS --> CREDENTIALS[Credentials]
    
    %% Application Launch
    APP_LAUNCH --> HEALTH_CHECK[Health Check]
    APP_LAUNCH --> SERVICE_START[Service Startup]
    APP_LAUNCH --> MONITORING_INIT[Initialize Monitoring]
    
    HEALTH_CHECK --> MODEL_VALIDATION[Validate Models]
    HEALTH_CHECK --> DEPENDENCY_CHECK[Check Dependencies]
    SERVICE_START --> STREAMLIT_SERVER[Start Streamlit Server]
    MONITORING_INIT --> METRICS_SETUP[Setup Metrics Collection]
    MONITORING_INIT --> LOGGING_SETUP[Setup Logging]
    
    %% Integration Points
    INTEGRATION[External Integrations] --> CAMERA_SYSTEMS[Camera Systems]
    INTEGRATION --> CLOUD_STORAGE[Cloud Storage]
    INTEGRATION --> DATABASES[Databases]
    INTEGRATION --> API_SERVICES[API Services]
    
    CAMERA_SYSTEMS --> RTSP_CAMERAS[RTSP Cameras]
    CAMERA_SYSTEMS --> USB_CAMERAS[USB Cameras]
    CAMERA_SYSTEMS --> IP_CAMERAS[IP Cameras]
    
    CLOUD_STORAGE --> AWS_S3[AWS S3]
    CLOUD_STORAGE --> AZURE_BLOB[Azure Blob Storage]
    CLOUD_STORAGE --> GCP_STORAGE[Google Cloud Storage]
    
    DATABASES --> POSTGRESQL[PostgreSQL]
    DATABASES --> MONGODB[MongoDB]
    DATABASES --> REDIS[Redis Cache]
    
    API_SERVICES --> REST_APIS[REST APIs]
    API_SERVICES --> WEBHOOKS[Webhooks]
    API_SERVICES --> MICROSERVICES[Microservices]
    
    %% Scaling & Load Balancing
    SCALING[Scaling Strategy] --> HORIZONTAL[Horizontal Scaling]
    SCALING --> VERTICAL[Vertical Scaling]
    SCALING --> LOAD_BALANCER[Load Balancer]
    
    HORIZONTAL --> MULTI_INSTANCE[Multiple Instances]
    HORIZONTAL --> CONTAINER_ORCHESTRATION[Container Orchestration]
    VERTICAL --> RESOURCE_SCALING[Resource Scaling]
    LOAD_BALANCER --> NGINX[Nginx Load Balancer]
    LOAD_BALANCER --> CLOUD_LB[Cloud Load Balancer]
    
    %% Monitoring & Observability
    MONITORING[Monitoring & Observability] --> APP_MONITORING[Application Monitoring]
    MONITORING --> INFRA_MONITORING[Infrastructure Monitoring]
    MONITORING --> LOG_AGGREGATION[Log Aggregation]
    
    APP_MONITORING --> METRICS_COLLECTION[Metrics Collection]
    APP_MONITORING --> PERFORMANCE_TRACKING[Performance Tracking]
    INFRA_MONITORING --> RESOURCE_MONITORING[Resource Monitoring]
    INFRA_MONITORING --> HEALTH_MONITORING[Health Monitoring]
    LOG_AGGREGATION --> CENTRALIZED_LOGGING[Centralized Logging]
    LOG_AGGREGATION --> LOG_ANALYSIS[Log Analysis]
    
    %% Security
    SECURITY[Security Measures] --> ACCESS_CONTROL[Access Control]
    SECURITY --> DATA_PROTECTION[Data Protection]
    SECURITY --> NETWORK_SECURITY[Network Security]
    
    ACCESS_CONTROL --> AUTHENTICATION[Authentication]
    ACCESS_CONTROL --> AUTHORIZATION[Authorization]
    DATA_PROTECTION --> ENCRYPTION[Data Encryption]
    DATA_PROTECTION --> PRIVACY[Privacy Controls]
    NETWORK_SECURITY --> FIREWALL[Firewall Rules]
    NETWORK_SECURITY --> SSL_TLS[SSL/TLS]
    
    %% Styling
    classDef deployment fill:#4caf50,color:#fff
    classDef environment fill:#2196f3,color:#fff
    classDef dependencies fill:#9c27b0,color:#fff
    classDef integration fill:#ff9800,color:#fff
    classDef scaling fill:#00bcd4,color:#fff
    classDef monitoring fill:#795548,color:#fff
    classDef security fill:#f44336,color:#fff
    
    class DEPLOYMENT,APP_LAUNCH,SERVICE_START,STREAMLIT_SERVER deployment
    class DEV_ENV,PROD_ENV,DOCKER_ENV,CLOUD_ENV,LOCAL_SETUP,SERVER_SETUP environment
    class PYTHON_DEPS,SYSTEM_DEPS,GPU_DEPS,ULTRALYTICS,STREAMLIT,OPENCV dependencies
    class INTEGRATION,CAMERA_SYSTEMS,CLOUD_STORAGE,DATABASES,API_SERVICES integration
    class SCALING,HORIZONTAL,VERTICAL,LOAD_BALANCER,MULTI_INSTANCE scaling
    class MONITORING,APP_MONITORING,INFRA_MONITORING,LOG_AGGREGATION monitoring
    class SECURITY,ACCESS_CONTROL,DATA_PROTECTION,NETWORK_SECURITY security
```

---

## 📝 Diagram Usage Guide

### How to Use These Diagrams

1. **System Architecture**: Use this to understand the overall structure and component relationships
2. **Application Flow**: Follow this to understand the complete user journey and processing pipeline
3. **Model Loading**: Reference this for understanding model management and caching strategies
4. **Video Processing**: Use this for understanding real-time video processing workflows
5. **Inference Pipeline**: Reference this for understanding AI model processing details
6. **Task-Specific Flows**: Use these for understanding how different AI tasks are handled
7. **Data Flow & State**: Reference this for understanding state management and data persistence
8. **Deployment Architecture**: Use this for understanding deployment and integration strategies

### Rendering the Diagrams

To render these Mermaid diagrams:

1. **GitHub/GitLab**: These platforms natively support Mermaid diagrams
2. **Mermaid Live Editor**: Copy and paste into https://mermaid.live/
3. **VS Code**: Use the "Mermaid Preview" extension
4. **Documentation Sites**: Most modern documentation platforms support Mermaid
5. **Export Options**: Can be exported as SVG, PNG, or PDF for presentations

### Customization

These diagrams can be customized by:
- Modifying the styling classes at the bottom of each diagram
- Adding or removing components based on your specific implementation
- Adjusting the flow paths to match your deployment architecture
- Adding additional detail nodes for specific use cases

---

*This comprehensive diagram collection provides a complete visual understanding of the YOLO Vision Studio architecture, from high-level system design to detailed processing workflows.*