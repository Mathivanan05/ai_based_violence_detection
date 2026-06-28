import speech_recognition as sr

# Initialize 
recognizer = sr.Recognizer()

class SpeechRecognition:
    def __init__(self, file_path):
        self.file_path = file_path

    def audio_to_text(self):
        with sr.AudioFile(self.file_path) as source:
            print("Processing audio file...")
            
            audio = recognizer.record(source)

            try:
                text = recognizer.recognize_google(audio)
                # print("Recognized Text:", text)
                return text
            
            except sr.UnknownValueError:
                print("Could not understand audio")
                return "Nil"
            
            except sr.RequestError:
                print(" API unavailable")
                return 'Nil'

sp = SpeechRecognition('testing/audio.wav')