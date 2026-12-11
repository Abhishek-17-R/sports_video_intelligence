# AI-Based Sports Video Intelligence System (Cricket-Focused)

A CPU-optimized, multimodal cricket match video intelligence platform built with Python 3.11, OpenCV, Ultralytics YOLO, ByteTrack, FFmpeg, Librosa, `faster-whisper`, CLIP (`openai/clip-vit-base-patch32`), FAISS, ReportLab, and Streamlit.

## Features
- **Video Processing Engine (`src/video/`)**: Validates MP4/AVI/MOV/MKV/WEBM files, extracts FFprobe/OpenCV metadata, streams sampled frames without loading entire videos into RAM, and generates timestamped frame manifests and preview contact sheets.
- **Object Detection (`src/vision/object_detector.py`)**: CPU-friendly YOLO (`yolo11n.pt` / `yolov8n.pt`) detection with configurable confidence threshold, structured JSON/CSV exports, and a clean `BaseCricketDetector` interface for future custom cricket-trained models.
- **Player Tracking (`src/vision/object_tracker.py`)**: Multi-frame player tracking using Ultralytics ByteTrack with an IOU/centroid fallback tracker, temporary numeric Track IDs (no facial recognition), motion trails, and browser-playable H.264 annotated MP4 output.
- **Cricket Analytics (`src/cricket/`)**: Frame-by-frame player counts, movement kinematics, spatial field occupancy heatmaps, experimental heuristic action recognition, and a timestamp-aligned candidate event timeline.
- **Audio Intelligence (`src/audio/`)**: FFmpeg 16 kHz mono WAV extraction (graceful handling for silent videos), RMS energy & waveform visualization, experimental acoustic surge/transient detection, and `faster-whisper` timestamped commentary transcription.
- **Multimodal Visual-Text Search (`src/multimodal/`)**: CLIP frame & text embeddings indexed in FAISS (`IndexFlatIP`) for natural-language frame search and timestamped video jump playback.
- **Automated Reporting (`src/analytics/`)**: Exports comprehensive JSON, dark-themed HTML, and ReportLab PDF reports.
- **Interactive Dark Streamlit Dashboard (`app.py`, `dashboard/`)**: 7-tab analytics workspace (Overview, Video Intelligence, Player Tracking, Cricket Analytics, Audio Intelligence, Multimodal Search, Reports).

## Setup & Launch
1. Activate or use the Python 3.11 virtual environment:
   ```powershell
   .venv\Scripts\python.exe --version
   ```
2. Install dependencies (if setting up fresh, install CPU PyTorch wheels first):
   ```powershell
   .venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Launch the Streamlit application:
   ```powershell
   .venv\Scripts\python.exe -m streamlit run app.py
   ```
4. Optional CLI pipeline execution:
   ```powershell
   .venv\Scripts\python.exe main.py --video data\input_videos\ab_de_villiers_47_17_ipl2012.mp4 --sample-fps 1.0 --max-frames 30
   ```
5. Run automated tests:
   ```powershell
   .venv\Scripts\python.exe -m pytest -v
   ```

## Hardware & Design Constraints
- Designed for Windows 11, 16 GB RAM, Intel integrated graphics, CPU-only execution.
- Uses frame sampling (`sample_fps`), configurable resize width (`640px` default), `max_frames` caps, and disk result caching (`data/processed/<video_id>/analysis_result.json`).
- **Scope & Limitations**:
  - Generic COCO-pretrained YOLO models (`yolo11n.pt` / `yolov8n.pt`) reliably detect `person` and only approximate `sports ball` / `baseball bat`; they do not verify cricket balls, bats, or stumps.
  - Tracking IDs are temporary visual numbers, not real player identities.
  - Action labels, sound bursts, and timeline events are experimental candidates and do not represent official scoring or umpiring.
