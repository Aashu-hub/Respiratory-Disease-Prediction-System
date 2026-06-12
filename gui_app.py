import tkinter as tk
from tkinter import filedialog
import numpy as np
import librosa
from tensorflow.keras.models import load_model
import sounddevice as sd
from scipy.io.wavfile import write
import noisereduce as nr

# LOAD MODEL
model = load_model("respiratory_model_87.keras")

# CLASS PREDICTION FUNCTION
def final_prediction(label):

    if label == 0:
        return (
            "No abnormality detected\n\n"
            "Disease: None\n"
            "Severity: Normal\n"
            "Suggestion: Maintain healthy lifestyle and regular checkups."
        )

    elif label == 1:
        return (
            "Abnormality detected\n\n"
            "Disease: Probable Pneumonia / Fibrosis\n"
            "Severity: Mild/Moderate\n"
            "Suggestion: Consult pulmonologist and avoid cold environments."
        )

    elif label == 2:
        return (
            "Abnormality detected\n\n"
            "Disease: Probable Asthma\n"
            "Severity: Mild/Moderate\n"
            "Suggestion: Avoid dust/smoke and follow inhaler schedule."
        )

    elif label == 3:
        return (
            "Abnormality detected\n\n"
            "Disease: Probable COPD\n"
            "Severity: Severe\n"
            "Suggestion: Seek medical attention and monitor breathing regularly."
        )


# PREPROCESS AUDIO
def preprocess(file_path):

    audio, sr = librosa.load(file_path, sr=22050)
    # Noise Reduction
    audio = nr.reduce_noise(
        y=audio,
        sr=sr
    )

    # Trim silence
    audio, _ = librosa.effects.trim(audio)

    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=128,
        fmax=8000
    )

    log_mel = librosa.power_to_db(mel_spec, ref=np.max)

    # FIX SIZE
    if log_mel.shape[1] < 128:

        pad_width = 128 - log_mel.shape[1]

        log_mel = np.pad(
            log_mel,
            ((0, 0), (0, pad_width)),
            mode='constant'
        )

    else:
        log_mel = log_mel[:, :128]

    # NORMALIZE
    log_mel = (
        log_mel - np.min(log_mel)
    ) / (
        np.max(log_mel) - np.min(log_mel) + 1e-8
    )

    # RESHAPE
    log_mel = log_mel[np.newaxis, ..., np.newaxis]

    return log_mel


# PREDICT FUNCTION
def upload_and_predict():

    file_path = filedialog.askopenfilename(
        filetypes=[("WAV files", "*.wav")]
    )

    if not file_path:
        return

    x = preprocess(file_path)

    pred = model.predict(x)

    label = np.argmax(pred)

    result = final_prediction(label)

    result_label.config(text=result)
    # LIVE MICROPHONE RECORDING
def record_and_predict():

    duration = 10  # seconds
    sample_rate = 22050

    result_label.config(
        text="Recording breathing sound..."
    )

    root.update()

    recording = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype='float32'
    )

    sd.wait()

    # Save recording
    write(
        "temp.wav",
        sample_rate,
        recording
    )

    result_label.config(
        text="Analyzing audio..."
    )

    root.update()

    # Predict
    x = preprocess("temp.wav")

    pred = model.predict(x)

    label = np.argmax(pred)

    result = final_prediction(label)

    result_label.config(text=result)


# TKINTER WINDOW
root = tk.Tk()

root.title("Respiratory Disease Prediction System")

root.geometry("850x650")
root.configure(bg="#f4f6f8")


title = tk.Label(
    root,
    text="AI-Based Respiratory Disease Prediction System",
    font=("Arial", 24, "bold"),
    bg="#f4f6f8",
    fg="#1f3b5b"
)

title.pack(pady=25)


subtitle = tk.Label(
    root,
    text="Real-Time Lung Sound Analysis using CNN and Log-Mel Spectrograms",
    font=("Arial", 11),
    bg="#f4f6f8",
    fg="#4f5d75"
)

subtitle.pack(pady=5)

instruction = tk.Label(
    root,
    text="Upload respiratory audio or record breathing for 10 seconds near microphone.",
    font=("Arial", 11),
    bg="#f4f6f8",
    fg="#555555"
)

instruction.pack(pady=20)

upload_button = tk.Button(
    root,
    text="Upload Breathing Audio",
    command=upload_and_predict,
    font=("Arial", 14, "bold"),
    bg="#5dade2",
    fg="white",
    width=25,
    height=2,
    relief="flat",
    cursor="hand2"
)

upload_button.pack(pady=15)

record_button = tk.Button(
    root,
    text="Record Live Breathing",
    command=record_and_predict,
    font=("Arial", 14, "bold"),
    bg="#58d68d",
    fg="white",
    width=25,
    height=2,
    relief="flat",
    cursor="hand2"
)

record_button.pack(pady=10)


result_label = tk.Label(
    root,
    text="Prediction result will appear here",
    font=("Arial", 13),
    bg="white",
    fg="#2c3e50",
    justify="left",
    wraplength=650,
    padx=20,
    pady=20,
    relief="groove",
    bd=2
)

result_label.pack(pady=40, ipadx=10, ipady=10)

root.mainloop()