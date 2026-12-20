# AI Indoor Scene Understanding & 2D Digital Twin Prototype

AI Indoor Scene Understanding & 2D Digital Twin Prototype is a Python-based application designed to analyze indoor environments using artificial intelligence and computer vision. It uses a pretrained YOLOv8 Nano model to detect and identify objects in indoor images and transforms the detection results into meaningful scene information.

The application provides an interactive platform for understanding indoor spaces through object detection, room type estimation, spatial relationship analysis, scene graph visualization, automated room descriptions, and 2D layout representation. It also includes room comparison, model evaluation, and an NLP-based voice assistant that allows users to ask questions about the analyzed scene.

>**Project scope**:The project focuses on developing an intelligent indoor scene analysis system that combines computer vision, sp atial analysis, and interactive visualization. Its scope includes:

- Detecting and identifying objects in indoor images.
- Searching for specific detected objects.
- Estimating room categories based on detected objects.
- Analyzing spatial relationships between objects.
- Representing object relationships through a visual scene graph.
- Generating descriptions of indoor environments.
- Visualizing room layouts in 2D and estimated 3D-style views.
- Comparing two indoor environments.
- Evaluating detection results using precision, recall, and F1-score.
- Allowing users to interact with scene information through text and voice-based questions.
- Supporting image upload, webcam capture, and downloadable analysis results.

## Demo Video

Watch the project demonstration here:

[Click to Watch Demo](https://youtu.be/bczOa4vpTBg))

## Features

1. **AI Object Detection** — detects supported object classes using the pretrained YOLOv8 Nano ONNX model.
2. **Interactive Object Search** — find and highlight detected object categories.
3. **Room Type Estimation** — estimates a likely room category using weighted, rule-based evidence from detected objects. This is not a separately trained room-classification model.
4. **Spatial Relationship Analysis** — describes approximate relationships using 2D image coordinates.
5. **Visual Scene Graph** — displays a simplified graph of detected objects and nearby relationships.
6. **Automated Room Description** — creates a template-based summary from the current scene results.
7. **2D Room Layout** — provides an image-space layout based on detected object positions; it is not a measured floor plan.
8. **Estimated 3D Scene Visualization** — provides an illustrative 3D-style view; it does not reconstruct real-world depth or geometry.
9. **Room Comparison** — compares results from two indoor images.
10. **Manual Model Evaluation** — calculates count-based precision, recall, and F1 from manually supplied ground-truth class counts. It does not calculate bounding-box IoU or mAP.
11. **NLP + Voice Scene Assistant** — answers supported questions using rule-based logic over the current detections; optional speech transcription and spoken responses are provided.
12. **Assistant Capabilities** — explains supported questions and limitations of the assistant.

Additional interface capabilities include image upload, webcam photo capture (where supported), annotated-image export, and CSV export of detection results.

## Technologies

- Python
- Streamlit
- OpenCV
- NumPy
- ONNX Runtime
- Pillow
- SpeechRecognition (optional speech-to-text; Google recognition requires an internet connection)
- pyttsx3 (optional local text-to-speech)
- YOLOv8 Nano pretrained model in ONNX format

## Project structure


AI_Indoor_Scene_Understanding/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   └── yolov8n.onnx
└── screenshots/
    ├── main-interface.png
    ├── object-detection.png
    ├── scene-analysis.png
    ├── scene-visualization.png
    └── voice-assistant.png



## Setup

### 1. Create and activate a virtual environment (recommended)

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Run the application

From the project folder:

```powershell
python -m streamlit run app.py
```

Streamlit will show a local address in the terminal, usually `http://localhost:8501`. If that port is busy, it may select another port.

## Voice features

- Speech transcription uses the SpeechRecognition package and an online recognition service. An active internet connection is required for this recognition method.
- Text-to-speech uses pyttsx3 and runs locally.
- Browser microphone recording depends on the Streamlit audio-input component and browser microphone permission.
- If voice packages are unavailable, the image-analysis features can still be used.

## Evaluation notes

The manual evaluation panel compares manually entered ground-truth object counts with predicted class counts. Its precision, recall, and F1 values are only as reliable as the manually entered labels.

Do not interpret a high score on a small number of images as general model accuracy. For a stronger evaluation, use a larger, varied set of indoor images with carefully verified labels and a clearly documented evaluation protocol. This prototype's count-based evaluation is not equivalent to object-detection mAP or IoU-based evaluation.

## Limitations

- Object detection depends on the pretrained model's supported classes and performance.
- Room type estimation is rule-based.
- Spatial relationships are approximated from 2D image positions.
- The scene graph is a simplified visualization of detected objects.
- Room descriptions and scene-assistant answers are rule-based/template-based, not generated by a large language model.
- The 2D layout is not a measured floor plan.
- The 3D-style view is illustrative and is not true 3D reconstruction.
- The application does not maintain a live, sensor-connected building model and is not a complete physical digital twin.
- Online speech recognition requires internet access.

## Future improvements

- Evaluate object detection on a larger labelled dataset using standard object-detection metrics.
- Improve room-type estimation with a separately trained classifier.
- Add calibrated depth estimation and 3D reconstruction.
- Incorporate structured 3D building data and real or simulated sensor streams.
- Extend the scene assistant with a more capable NLP model.


## Author

**Asmara Imran**  
BS Information Technology (BS IT)  
The Islamia University of Bahawalpur, Pakistan

**Project:** AI Indoor Scene Understanding & 2D Digital Twin Prototype

