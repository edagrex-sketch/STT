"""Script CLI de prueba para transcripción 100% offline con faster-whisper.

Versión actualizada del script original `test.py` que utiliza el modelo
empaquetado localmente en `models/faster-whisper-large-v3-turbo` sin internet.
"""

from pathlib import Path

from stt_engine import (
    BASE_DIR,
    DEFAULT_MODEL_DIR,
    export_transcription,
    load_whisper_model,
    transcribe_audio,
)


def main() -> None:
    audio_path = BASE_DIR / "sample_audios" / "audio3.mp3"
    output_dir = BASE_DIR / "outputs"

    print(f"Cargando modelo local offline desde: {DEFAULT_MODEL_DIR}")
    model = load_whisper_model(
        model_dir=DEFAULT_MODEL_DIR,
        device="cpu",
        compute_type="int8",
    )

    print(f"Transcribiendo {audio_path.name}...")
    result = transcribe_audio(
        audio_path=audio_path,
        model=model,
        language="es",
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )

    print(
        f"Idioma detectado '{result['language']}' "
        f"(probabilidad: {result['language_probability']:.2%}) "
        f"en {result['processing_time_sec']:.2f}s"
    )
    for seg in result["segments"]:
        print(f"[{seg['start']:.2f}s -> {seg['end']:.2f}s] {seg['text']}")

    exported = export_transcription(result, output_dir, "transcripcion")
    print(f"\n¡Transcripción guardada en 'outputs/{exported['txt_file']}' y 'outputs/{exported['srt_file']}'!")


if __name__ == "__main__":
    main()
