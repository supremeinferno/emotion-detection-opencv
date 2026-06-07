# Emotion-Aware Object Detection Pipeline
**Submitted by:** Pranav Garg | **Roll Number:** 1024170298  
**ELC Activity:** Multimodal Sentiment Analysis & Emotion-Related Object Detection

---

## Project Overview
A real-time pipeline combining **YOLOv8** (person detection) and **DeepFace** (emotion recognition) to detect and classify human emotions from webcam or video input. Annotated with color-coded HUD overlays per emotion class.

---

## Dataset Links
| Dataset | Link | Usage |
|---------|------|-------|
| FER2013 (Facial Expression Recognition) | https://www.kaggle.com/datasets/msambare/fer2013 | Emotion model training & evaluation |
| COCO (via Ultralytics coco8.yaml) | Auto-downloaded by YOLOv8 on first val() call | Person detection evaluation |

> **Note:** FER2013 is downloaded automatically via KaggleHub inside the notebook. Requires a Kaggle account and API key.

---

## Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Set Up Kaggle API for Auto-Download
Create `~/.kaggle/kaggle.json` with your credentials:
```json
{"username": "your_username", "key": "your_api_key"}
```
Or manually download FER2013 from Kaggle and extract to `./fer2013/`

### 3. Run the Notebook
Open and run all cells in order:
```bash
jupyter notebook emotion_detection.ipynb
```

---

## Notebook Structure

| Section | Description |
|---------|-------------|
| **Optional: Download FER2013** | Programmatic dataset download via KaggleHub |
| **1. Imports and Setup** | All library imports |
| **2. YOLODetector** | YOLOv8 person detection + ByteTrack tracking |
| **3. EmotionRecognizer** | DeepFace face ROI extraction + emotion classification |
| **4. Visual Annotator** | HUD box drawing, labels, status panel |
| **5. Main Pipeline** | CLI argument parsing + full webcam/video loop |
| **6. Model Evaluation** | Confusion matrix + YOLOv8 val metrics |

---

## Running the Pipeline (from notebook Cell 5)

**Webcam mode (default):**
```python
# In notebook: args are auto-set to defaults
main()  # Uses webcam, skip-frames=3, yolov8n.pt
```

**Video file mode:**
```python
import sys
sys.argv = ['', '--source', 'video', '--path', 'your_video.mp4', '--output', 'result.mp4']
main()
```

**CLI (if converted to .py):**
```bash
python emotion_detection.py --source webcam
python emotion_detection.py --source video --path input.mp4 --output out.mp4 --skip-frames 5
```

### Arguments
| Argument | Default | Description |
|----------|---------|-------------|
| `--source` | `webcam` | Input source: `webcam` or `video` |
| `--path` | `""` | Path to video file (required if source=video) |
| `--output` | `""` | Output video save path (optional) |
| `--skip-frames` | `3` | Run DeepFace every N frames (higher = faster) |
| `--model` | `yolov8n.pt` | YOLOv8 model variant |

---

## Running Evaluation (Cell 6)

```python
# YOLOv8 detection metrics on COCO8
evaluate_yolo_detector(model_name="yolov8n.pt")

# DeepFace emotion metrics on FER2013 test set
evaluate_emotion_recognizer(test_dataset_dir, max_images_per_class=100)
```
Outputs: classification report (precision/recall/F1 per class) + confusion matrix PNG

---

## Emotion Classes & HUD Colors
| Emotion | Color |
|---------|-------|
| Happy | Neon Green |
| Sad | Warm Blue |
| Angry | Bright Red |
| Surprise | Neon Orange |
| Fear | Mystical Purple |
| Disgust | Olive Teal |
| Neutral | Silver Gray |

---

## Notes
- First run downloads YOLOv8 weights (~6MB) and DeepFace FER model (~500MB) automatically
- Headless environments (no display): use `--output result.mp4` to save instead of display
- Press **Q** to quit the live display window
