from youtube_video_download import YouTubeVideoURL
from speech_to_text import SpeechRecognition
from hatespeech_recoganition import HateSpeechDetector
from audio_detector import AudioClassifier
from violence_detection import ViolenceDetector

url = input("Enter the YouTube video URL: ").strip()
yt_download = YouTubeVideoURL(url)
video_path, audio_path = yt_download.download_youtube_video()

audio_path = 'testing/audio.wav'
speechrecognition = SpeechRecognition(audio_path)
text = speechrecognition.audio_to_text()

detector = HateSpeechDetector()
label, confidence = detector.predict(text)

classifier = AudioClassifier(
    model_path="audio.h5",
)
# Predict
audio = classifier.predict("testing/audio.wav")

detector = ViolenceDetector("saved_models/video.h5", "testing/video.mp4")
timestamps, duration = detector.run()

# Step 1: Round off timestamps to integers
rounded_times = [int(t) for t in timestamps]

# Step 2: Remove duplicates and sort
unique_times = sorted(set(rounded_times))

# Step 3: Find continuous segments (>= 2 sec)
continuous_segments = []
current_segment = [unique_times[0]] if unique_times else []

for i in range(1, len(unique_times)):
    if unique_times[i] == unique_times[i - 1] + 1:
        current_segment.append(unique_times[i])
    else:
        if len(current_segment) >= 2:
            continuous_segments.append(current_segment)
        current_segment = [unique_times[i]]

# Check last segment
if current_segment and len(current_segment) >= 2:
    continuous_segments.append(current_segment)

# Step 4: Calculate total violence duration
violence_duration = sum(len(segment) for segment in continuous_segments)

# Step 5: Compare with 5% of total duration
threshold = 0.30 * duration

print("Total video duration (seconds):", int(duration))

if violence_duration >= threshold:
    print("Violence detected!")
    print("Rounded & unique timestamps:", unique_times)
    print("Continuous segments:", continuous_segments)
    print("Violence duration:", violence_duration, "seconds")
else:
    print("No significant violence detected.")

print(label)
if audio == 'gun_shot':
    print("audio")
else:
    print("The audio contains no gun sound")
