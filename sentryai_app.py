"""
SentryAI Backend — Flask API
Integrates: YouTube download, speech recognition, hate speech, audio classification, violence detection
Run: pip install flask flask-cors yt-dlp
Then: python sentryai_app.py
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import threading
import uuid
import time

app = Flask(__name__, static_folder=".")
CORS(app)

# In-memory job store
jobs = {}

def run_analysis(job_id, url=None, video_path=None):
    """Full pipeline: download → STT → hate speech → audio → violence"""
    try:
        jobs[job_id]["status"] = "downloading"
        jobs[job_id]["progress"] = 5

        # ── Step 1: Download ──────────────────────────────────────────────
        if url:
            from youtube_video_download import YouTubeVideoURL
            yt = YouTubeVideoURL(url)
            video_path, audio_path = yt.download_youtube_video()
        else:
            # Uploaded file: derive audio path alongside video
            base = os.path.splitext(video_path)[0]
            audio_path = "testing/audio" + ".wav"
            # If you have ffmpeg: os.system(f"ffmpeg -i {video_path} {audio_path} -y")

        jobs[job_id]["status"] = "transcribing"
        jobs[job_id]["progress"] = 25

        # ── Step 2: Speech → Text ─────────────────────────────────────────
        from speech_to_text import SpeechRecognition
        sr = SpeechRecognition(audio_path)
        text = sr.audio_to_text()
        jobs[job_id]["transcript"] = text

        jobs[job_id]["status"] = "hate_speech"
        jobs[job_id]["progress"] = 45

        # ── Step 3: Hate Speech ───────────────────────────────────────────
        from hatespeech_recoganition import HateSpeechDetector
        detector = HateSpeechDetector()
        label, confidence = detector.predict(text)
        jobs[job_id]["hate_speech"] = {"label": label, "confidence": float(confidence)}

        jobs[job_id]["status"] = "audio_classification"
        jobs[job_id]["progress"] = 60

        # ── Step 4: Audio Events (gun shots, etc.) ────────────────────────
        from audio_detector import AudioClassifier
        classifier = AudioClassifier(model_path="audio.h5")
        audio_event = classifier.predict(audio_path)
        if hasattr(audio_event, "__class__") and audio_event.__class__.__name__ != "str":
            audio_event = str(audio_event)  # or use audio_event.label if it has one
        jobs[job_id]["audio_event"] = audio_event

        jobs[job_id]["status"] = "violence_detection"
        jobs[job_id]["progress"] = 75

        # ── Step 5: Violence Detection ────────────────────────────────────
        from violence_detection import ViolenceDetector
        vd = ViolenceDetector("saved_models/video.h5", video_path)
        timestamps, duration = vd.run()

        # Process timestamps into segments
        rounded_times   = sorted(set(int(t) for t in timestamps))
        segments        = []
        current         = [rounded_times[0]] if rounded_times else []

        for i in range(1, len(rounded_times)):
            if rounded_times[i] == rounded_times[i - 1] + 1:
                current.append(rounded_times[i])
            else:
                if len(current) >= 4:
                    segments.append(current)
                current = [rounded_times[i]]
        if current and len(current) >= 4:
            segments.append(current)

        violence_duration = sum(len(s) for s in segments)
        threshold         = 0.70 * duration
        violence_detected = violence_duration >= threshold

        # ── Build flagged_segments list for dashboard ─────────────────────
        def fmt(sec):
            return f"{int(sec)//60:02d}:{int(sec)%60:02d}"

        flagged_segments = []
        for seg in segments:
            start, end = seg[0], seg[-1]
            flagged_segments.append({
                "start":    fmt(start),
                "end":      fmt(end),
                "type":     "Violence",
                "severity": "High" if (end - start) > 3 else "Medium",
                "confidence": 90
            })

        # Add gun-shot event if detected
        if audio_event == "gun_shot":
            flagged_segments.append({
                "start": "??:??", "end": "??:??",
                "type": "Weapon (audio)", "severity": "Critical", "confidence": 95
            })

        # Add hate speech event if detected
        if label in ("hate", "offensive", "Neutral"):
            flagged_segments.append({
                "start": "??:??", "end": "??:??",
                "type": "Verbal Abuse / Hate Speech",
                "severity": "High",
                "confidence": round(float(confidence) * 100)
            })

        violent_pct = round((violence_duration / duration) * 100) if duration else 0
        safe_pct    = 100 - violent_pct

        jobs[job_id].update({
            "status":           "done",
            "progress":         100,
            "duration":         fmt(duration),
            "duration_sec":     int(duration),
            "violence_detected": violence_detected,
            "violence_duration": violence_duration,
            "violent_pct":      violent_pct,
            "safe_pct":         safe_pct,
            "flagged_segments": flagged_segments,
            "flagged_count":    len(flagged_segments),
            "continuous_segments": [[fmt(s[0]), fmt(s[-1])] for s in segments],
            "child_safe":       not violence_detected and label not in ("hate","offensive","Hate","Offensive"),
        })

    except Exception as e:
        jobs[job_id]["status"]  = "error"
        jobs[job_id]["error"]   = str(e)
        jobs[job_id]["progress"] = 0


# ── API Routes ────────────────────────────────────────────────────────────────

@app.route("/api/analyze/url", methods=["POST"])
def analyze_url():
    data    = request.get_json()
    url     = data.get("url", "").strip()
    if not url:
        return jsonify({"error": "No URL provided"}), 400

    job_id  = str(uuid.uuid4())
    jobs[job_id] = {"status": "queued", "progress": 0}
    t = threading.Thread(target=run_analysis, args=(job_id,), kwargs={"url": url})
    t.daemon = True
    t.start()
    return jsonify({"job_id": job_id})


@app.route("/api/analyze/upload", methods=["POST"])
def analyze_upload():
    if "video" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f        = request.files["video"]
    job_id   = str(uuid.uuid4())
    os.makedirs("uploads", exist_ok=True)
    save_path = os.path.join("uploads", job_id + "_" + f.filename)
    f.save(save_path)

    jobs[job_id] = {"status": "queued", "progress": 0}
    t = threading.Thread(target=run_analysis, args=(job_id,), kwargs={"video_path": save_path})
    t.daemon = True
    t.start()
    return jsonify({"job_id": job_id})


@app.route("/api/status/<job_id>")
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/")
def index():
    return send_from_directory(".", "sentryai.html")


if __name__ == "__main__":
    print("SentryAI backend running → http://localhost:5000")
    app.run(host='0.0.0.0', debug=False, port=5000)