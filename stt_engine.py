"""Motor de reconocimiento automático del habla (STT) 100% offline.

Utiliza la librería Open Source `faster-whisper` (basada en CTranslate2) y
modelos almacenados localmente en disco, sin realizar conexiones a internet.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Forzar ejecución estrictamente offline antes de importar faster_whisper / huggingface_hub
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import av
from faster_whisper import WhisperModel

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = BASE_DIR / "models" / "faster-whisper-large-v3-turbo"
SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".ogg", ".m4a", ".flac", ".webm", ".opus", ".aac"}
REQUIRED_MODEL_FILES = ("config.json", "model.bin", "tokenizer.json")

_MODEL_CACHE: Dict[tuple[str, str, str], WhisperModel] = {}
_MODEL_LOCK = threading.Lock()


def validate_local_model(model_dir: Path = DEFAULT_MODEL_DIR) -> Dict[str, Any]:
    """Verifica que el modelo CTranslate2 exista localmente y esté completo."""
    model_path = Path(model_dir)
    missing = [name for name in REQUIRED_MODEL_FILES if not (model_path / name).is_file()]
    total_bytes = 0
    if model_path.is_dir():
        for file_path in model_path.iterdir():
            if file_path.is_file():
                total_bytes += file_path.stat().st_size

    return {
        "ready": len(missing) == 0,
        "model_name": model_path.name,
        "model_path": str(model_path),
        "missing_files": missing,
        "size_mb": round(total_bytes / (1024 * 1024), 2),
        "offline_mode": True,
    }


def load_whisper_model(
    model_dir: Path = DEFAULT_MODEL_DIR,
    device: str = "cpu",
    compute_type: str = "int8",
) -> WhisperModel:
    """Carga el modelo Whisper desde disco en modo 100% offline con caché en memoria."""
    status = validate_local_model(model_dir)
    if not status["ready"]:
        missing_str = ", ".join(status["missing_files"])
        raise FileNotFoundError(
            f"Modelo local incompleto en '{model_dir}'. Archivos faltantes: {missing_str}"
        )

    cache_key = (str(Path(model_dir).resolve()), device, compute_type)
    with _MODEL_LOCK:
        if cache_key not in _MODEL_CACHE:
            _MODEL_CACHE[cache_key] = WhisperModel(
                str(model_dir),
                device=device,
                compute_type=compute_type,
                local_files_only=True,
            )
        return _MODEL_CACHE[cache_key]


def decode_and_inspect_audio(audio_path: Path) -> Dict[str, Any]:
    """Valida e inspecciona metadatos del archivo de audio usando PyAV (sin FFmpeg externo)."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de audio: {path}")

    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("El archivo seleccionado no contiene ninguna pista de audio válida.")

        stream = audio_streams[0]
        duration_sec = 0.0
        if container.duration is not None:
            duration_sec = float(container.duration) / float(av.time_base)
        elif stream.duration is not None and stream.time_base is not None:
            duration_sec = float(stream.duration * stream.time_base)

        return {
            "filename": path.name,
            "size_kb": round(path.stat().st_size / 1024, 2),
            "duration_sec": round(duration_sec, 2),
            "sample_rate": stream.rate or 16000,
            "channels": stream.channels or 1,
            "codec": stream.codec_context.name if stream.codec_context else "desconocido",
        }


def transcribe_audio(
    audio_path: Path,
    model: WhisperModel,
    language: Optional[str] = "es",
    beam_size: int = 5,
    vad_filter: bool = True,
    condition_on_previous_text: bool = False,
) -> Dict[str, Any]:
    """Ejecuta el pipeline de conversión de Audio a Texto (STT) completamente offline."""
    audio_meta = decode_and_inspect_audio(audio_path)
    lang_param = None if not language or language == "auto" else language

    t_start = time.perf_counter()
    segments_gen, info = model.transcribe(
        str(audio_path),
        language=lang_param,
        beam_size=max(1, min(int(beam_size), 10)),
        vad_filter=bool(vad_filter),
        condition_on_previous_text=bool(condition_on_previous_text),
    )

    segments: List[Dict[str, Any]] = []
    full_text_parts: List[str] = []

    for idx, seg in enumerate(segments_gen, start=1):
        clean_text = seg.text.strip()
        if not clean_text:
            continue
        segments.append(
            {
                "id": idx,
                "start": round(float(seg.start), 2),
                "end": round(float(seg.end), 2),
                "text": clean_text,
                "avg_logprob": round(float(seg.avg_logprob), 3),
                "no_speech_prob": round(float(seg.no_speech_prob), 3),
            }
        )
        full_text_parts.append(clean_text)

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    duration = float(info.duration or audio_meta["duration_sec"] or 0.0)
    rtf = round(elapsed_sec / duration, 2) if duration > 0 else 0.0

    return {
        "audio": audio_meta,
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "duration_sec": round(duration, 2),
        "processing_time_sec": elapsed_sec,
        "real_time_factor": rtf,
        "full_text": " ".join(full_text_parts),
        "segments": segments,
        "params": {
            "language": language or "auto",
            "beam_size": beam_size,
            "vad_filter": vad_filter,
            "condition_on_previous_text": condition_on_previous_text,
        },
    }


def format_timestamp_srt(seconds: float) -> str:
    """Convierte segundos decimales al formato estándar de subtítulos SRT (HH:MM:SS,mmm)."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_txt_content(result: Dict[str, Any], include_timestamps: bool = True) -> str:
    """Construye la representación de texto plano (.txt) a partir de los segmentos."""
    if not include_timestamps:
        return result.get("full_text", "").strip() + "\n"

    lines = [
        f"[{seg['start']:.2f}s -> {seg['end']:.2f}s] {seg['text']}"
        for seg in result.get("segments", [])
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def build_srt_content(result: Dict[str, Any]) -> str:
    """Construye el archivo de subtítulos en formato SubRip (.srt)."""
    blocks: List[str] = []
    for idx, seg in enumerate(result.get("segments", []), start=1):
        start_tc = format_timestamp_srt(seg["start"])
        end_tc = format_timestamp_srt(seg["end"])
        blocks.append(f"{idx}\n{start_tc} --> {end_tc}\n{seg['text']}\n")
    return "\n".join(blocks)


def export_transcription(
    result: Dict[str, Any],
    output_dir: Path,
    base_name: str,
) -> Dict[str, str]:
    """Guarda la transcripción en disco en formatos .txt (con marcas de tiempo) y .srt."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in base_name).strip("_")
    safe_stem = safe_stem or "transcripcion"

    txt_path = out_dir / f"{safe_stem}.txt"
    srt_path = out_dir / f"{safe_stem}.srt"

    txt_path.write_text(build_txt_content(result, include_timestamps=True), encoding="utf-8")
    srt_path.write_text(build_srt_content(result), encoding="utf-8")

    return {
        "txt_file": txt_path.name,
        "srt_file": srt_path.name,
    }
