from faster_whisper import WhisperModel

model_size = "large-v3-turbo"
model = WhisperModel(model_size, device="cpu", compute_type="float32")

audio_path = "Audio3.mp3"  # Cambia por tu archivo real

print(f"Transcribiendo {audio_path}...")
segments, info = model.transcribe(
    audio_path,
    language="es",
    beam_size=5,
    vad_filter=True,
    condition_on_previous_text=False,
)

print(f"Idioma detectado '{info.language}' con probabilidad {info.language_probability:.2f}")

# Guardar transcripción en un archivo de texto
with open("transcripcion.txt", "w", encoding="utf-8") as f:
    for segment in segments:
        linea = f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}\n"
        print(linea.strip())
        f.write(linea)

print("\n¡Transcripción guardada en 'transcripcion.txt'!")