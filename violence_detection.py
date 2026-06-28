import cv2
import numpy as np
from tensorflow.keras.models import load_model

class ViolenceDetector:
    def __init__(self, model_path, video_path, img_size=128):
        self.model = load_model(model_path)
        self.video_path = video_path
        self.IMG_SIZE = img_size
        
        self.cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        self.violence_times = []   # store timestamps

        if not self.cap.isOpened():
            raise Exception("Error: Cannot open video")

        # ✅ Get video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)

        # ✅ Compute duration
        if self.fps != 0:
            self.duration = self.total_frames / self.fps
        else:
            self.duration = 0

    def preprocess(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.IMG_SIZE, self.IMG_SIZE))
        normalized = resized / 255.0
        return np.expand_dims(normalized, axis=0)

    def get_timestamp(self):
        frame_id = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        if self.fps == 0:
            return 0
        return frame_id / self.fps

    def run(self):
        print("Press 'q' to quit")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            # Preprocess
            input_img = self.preprocess(frame)

            # Predict
            prediction = self.model.predict(input_img, verbose=0)

            # Interpret
            if prediction[0][0] > 0.5:
                label = "Violence: TRUE"
                color = (0, 0, 255)

                # ✅ Save timestamp
                timestamp = self.get_timestamp()
                self.violence_times.append(timestamp)

            else:
                label = "Violence: FALSE"
                color = (0, 255, 0)

            # Display (skipped in headless mode)
            # cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        self.cap.release()
        # ✅ Return both timestamps and duration
        return self.violence_times, self.duration