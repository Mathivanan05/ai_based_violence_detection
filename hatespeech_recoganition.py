import re
import numpy as np
import spacy

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import one_hot
from tensorflow.keras.preprocessing.sequence import pad_sequences

class HateSpeechDetector:
    def __init__(self, model_path='saved_models/speech_detection.h5'):
        # Load model once
        self.model = load_model(model_path)
        
        # Load spaCy model
        self.nlp = spacy.load('en_core_web_sm')
        
        self.vocab_size = 10000
        self.sentence_length = 20
        
        self.labels = {
            0: 'Hate Speech',
            1: 'Offensive Language',
            2: 'Neutral'
        }

    # Step 1 + 2: Cleaning
    def clean_text(self, text):
        text = re.sub(r'[^a-zA-Z]', ' ', text)
        text = re.sub(r'[\s]+', ' ', text)
        return text.strip()

    # Step 3: Lemmatization
    def lemmatization(self, text):
        doc = self.nlp(text)
        return ' '.join([word.lemma_ for word in doc])

    # Step 4: Remove stopwords
    def remove_stopwords(self, text):
        doc = self.nlp(text)
        return ' '.join([word.text for word in doc if not word.is_stop])

    # Full preprocessing
    def preprocess(self, text):
        text = self.clean_text(text)
        text = self.lemmatization(text)
        text = self.remove_stopwords(text)

        onehot = one_hot(text, self.vocab_size)
        padded = pad_sequences([onehot], maxlen=self.sentence_length, padding='pre')

        return padded

    # Prediction
    def predict(self, text):
        processed = self.preprocess(text)

        prediction = self.model.predict(processed, verbose=0)
        class_id = np.argmax(prediction[0])
        print(class_id)
        confidence = prediction[0][class_id]

        return self.labels[class_id], confidence



# detector = HateSpeechDetector()

# while True:
#     user_input = input("\nEnter text (or type 'exit'): ")
    
#     if user_input.lower() == 'exit':
#         break
    
#     label, confidence = detector.predict(user_input)
    
#     print(f"Prediction: {label}")
#     print(f"Confidence: {confidence:.4f}")