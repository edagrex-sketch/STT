"""Descarga única del modelo Whisper large-v3-turbo (CTranslate2) para uso offline.

Este script se utiliza únicamente cuando se clona el repositorio desde GitHub
(donde los pesos del modelo se omiten por el límite de 100 MB por archivo).
Una vez descargado en `models/faster-whisper-large-v3-turbo/`, la aplicación
funciona 100% sin conexión a internet.
"""

from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
TARGET_DIR = Path(__file__).resolve().parent / "models" / "faster-whisper-large-v3-turbo"


def download_model() -> Path:
    """Descarga los archivos del modelo CTranslate2 en la carpeta local `models/`."""
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Descargando modelo '{REPO_ID}' (~1.54 GB) en:\n  {TARGET_DIR}\n")
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(TARGET_DIR),
    )
    print("\n¡Modelo descargado correctamente! Ya puedes ejecutar 'python app.py' sin internet.")
    return TARGET_DIR


if __name__ == "__main__":
    download_model()
