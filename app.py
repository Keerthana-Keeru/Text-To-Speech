import gradio as gr
from transformers import pipeline
import numpy as np
import wave

# Load TTS pipeline
tts_pipeline = pipeline("text-to-speech", model="facebook/mms-tts-eng")

# Function to generate speech from text and save as a valid WAV file
def generate_speech(text):
    result = tts_pipeline(text)
    audio_array = result["audio"]
    sampling_rate = result["sampling_rate"]

    # Ensure audio is in 16-bit PCM format
    audio_array = (audio_array * 32767).astype(np.int16)

    # Save as proper WAV file
    wav_file = "output.wav"
    with wave.open(wav_file, "wb") as wf:
        wf.setnchannels(1)  # mono
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sampling_rate)
        wf.writeframes(audio_array.tobytes())

    return wav_file

# Gradio UI
with gr.Blocks() as app:
    gr.Markdown("## 🎙️ Text-To-Speech App")

    text_input = gr.Textbox(label="Enter text to convert to speech")
    output_audio = gr.Audio(label="Generated Speech Output", type="filepath")
    submit_btn = gr.Button("Generate Speech")

    submit_btn.click(generate_speech, inputs=text_input, outputs=output_audio)

if __name__ == "__main__":
    app.launch(inbrowser=True)
