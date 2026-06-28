# SentryAI — Intelligent Video & Audio Content Moderator

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg?style=flat-square&logo=tensorflow)](https://tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-black.svg?style=flat-square&logo=flask)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Docker-Enabled-blue.svg?style=flat-square&logo=docker)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

SentryAI is a state-of-the-art, multi-modal content moderation system designed to automatically analyze and filter video content for policy violations. By integrating visual violence detection, audio event classification (e.g., gunshot detection), and speech transcription with natural language toxicity screening, SentryAI provides a comprehensive, end-to-end safety analysis of any video.

---

## 🌟 Features

- **Visual Violence Detection:** Frame-by-frame analysis using a Convolutional Neural Network (CNN) to detect visual violence and track precise time segments.
- **Audio Event Classification:** Mel Spectrogram feature extraction using Librosa coupled with a deep learning classifier to detect indicators like gunshots.
- **Speech Transcription & Text Moderation:** Automatic transcription via Google Web Speech API, followed by natural language processing (using spaCy and a text classifier) to identify hate speech and offensive content.
- **Asynchronous Processing Pipeline:** Background processing worker architecture that manages queue status and progress tracking.
- **Interactive Web Interface:** A modern dashboard utilizing Glassmorphism design aesthetics, visual graphs (Chart.js), interactive segment playback, and timeline marking.
- **Dockerized Ready:** Packaged with all system-level audio/video processing dependencies (FFmpeg, OpenCV, librosa system libraries) for easy cross-platform deployment.

---

## 🛠️ Architecture

SentryAI processes input media (either downloaded from YouTube or uploaded directly) through three distinct, parallel neural networks before compiling a unified safety report:

```mermaid
graph TD
    A[Input Video / YouTube URL] --> B[YouTube Downloader / File Upload]
    B --> C[Video Stream]
    B --> D[Audio Stream]
    
    C --> E[Violence Detector CNN]
    E --> E1[Visual Violence Timestamps]
    
    D --> F[Speech to Text STT]
    D --> G[Audio Event Classifier]
    
    F --> H[Hate Speech Detector]
    H --> H1[Toxicity Verdict & Confidence]
    
    G --> G1[Audio Event Label e.g., Gun Shot]
    
    E1 --> I[SentryAI Report Generator]
    H1 --> I
    G1 --> I
    
    I --> J[Modern Web Dashboard UI]
```

---

## 📋 Prerequisites

To run this application locally, you must install the following system dependencies (for audio extraction and image processing):

### Linux (Ubuntu/Debian)
```bash
sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1 libgl1-mesa-glx libglib2.0-0
```

### macOS
```bash
brew install ffmpeg libsndfile
```

---

## 🚀 Getting Started

### 1. Installation

Clone the repository and install the Python dependencies:

```bash
# Clone the repository
git clone https://github.com/Mathivanan05/ai_based_violence_detection.git
cd ai_based_violence_detection

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install -r requirements.txt

# Download the spaCy language model
python -m spacy download en_core_web_sm
```

### 2. Running the Web Application (Flask + Frontend)

Start the backend API server:

```bash
python sentryai_app.py
```

The server will start on `http://localhost:5000`. Open `http://localhost:5000` in your web browser to access the SentryAI moderation dashboard.

### 3. Running the CLI Interface

You can also run the pipeline directly via terminal to analyze any YouTube video:

```bash
python main.py
```
*You will be prompted to enter a YouTube video URL. The script will download, process, and print the resulting analysis logs.*

---

## 🐳 Docker Deployment

The application is fully containerized. You can build and run it without installing Python or local system dependencies:

```bash
# Build the Docker image
docker build -t sentryai .

# Run the container (binds to port 5000)
docker run -p 5000:5000 sentryai
```

---

## 📁 Repository Structure

```text
├── audio_detector.py         # Audio event classification model handler
├── violence_detection.py      # Video frame violence detection model handler
├── hatespeech_recoganition.py # Text-based hate speech detection model handler
├── speech_to_text.py          # Transcribes audio streams using SpeechRecognition
├── youtube_video_download.py  # Downloads audio/video streams via yt-dlp
├── sentryai_app.py            # Flask API server with async job worker
├── sentryai.html              # HTML/Tailwind/ChartJS Web Dashboard
├── main.py                    # CLI application entrypoint
├── dockerfile                 # Container configurations
├── requirements.txt           # Python package dependencies
├── saved_models/              # Directory holding pretrained models
│   ├── video.h5               # Video violence detection model
│   └── speech_detection.h5    # Hate speech NLP model
├── audio.h5                   # Pretrained audio classification model
└── testing/                   # Directory used for processing temporary media
```

---

## 📊 Evaluation & Models

- **Video Model:** Pretrained 3D-CNN / MobileNetV2 features for analyzing sequence frames, outputting probability scores for violent/non-violent scenes.
- **Audio Model:** Trained on the **UrbanSound8K** dataset, classifying 10 classes of environmental audio including gunshots, sirens, and car horns.
- **NLP Text Model:** Trained on twitter hate speech corpus using an LSTM network to categorize speech text into `Hate Speech`, `Offensive Language`, or `Neutral`.
