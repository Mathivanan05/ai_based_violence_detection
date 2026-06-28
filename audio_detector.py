import os
import numpy as np
import librosa
import pandas as pd
from tensorflow.keras.models import load_model
class AudioClassifier:
    def __init__(self, model_path, metadata_path=None):
        """
        model_path: path to audio.h5
        metadata_path: UrbanSound8K CSV (optional)
        """
        self.model = load_model(model_path)
        print("✅ Model loaded successfully")

        # Load metadata if available
        if metadata_path:
            self.audiofiles = pd.read_csv(metadata_path)
        else:
            self.audiofiles = None

        # Load class names (edit if needed)
        self.classes = [
            ['air_conditioner'], ['car_horn'], ['children_playing'],
            ['dog_bark'], ['drilling'], ['engine_idling'],
            ['gun_shot'], ['jackhammer'], ['siren'], ['street_music']
        ]

    def extract_features(self, filename):
        """Extract Mel Spectrogram features"""
        audiodata, sample_rate = librosa.load(filename, res_type='kaiser_fast')

        mels = np.mean(
            librosa.feature.melspectrogram(
                y=audiodata,
                sr=sample_rate,
                n_fft=1024
            ).T,
            axis=0
        )

        return mels, audiodata, sample_rate

    def get_actual_label(self, filename):
        """Get label from metadata (if available)"""
        if self.audiofiles is None:
            return "Unknown"

        file_name = os.path.basename(filename)
        match = self.audiofiles[
            self.audiofiles['slice_file_name'] == file_name
        ]

        if len(match) > 0:
            return match["class"].values[0]
        else:
            return "Unknown"

    def predict(self, filename, play_audio=False):
        """Predict audio class"""
        feature, audiodata, sample_rate = self.extract_features(filename)

        X = np.array([feature])

        prediction = self.model.predict(X, verbose=0)
        classid = np.argmax(prediction)

        predicted_label = self.classes[classid][0]
        actual_label = self.get_actual_label(filename)

        # print("Predicted:", predicted_label)
 

        return predicted_label

if __name__ == "__main__":
    # Initialize
    classifier = AudioClassifier(
        model_path="audio.h5",
    )

    # Predict
    # classifier.predict("urbansound8k/audio/fold1/7061-6-0-0.wav")