# Conversor de Audio a Texto — Aplicación de Escritorio Offline con faster-whisper

**Grupo:** `7A-TIID` · **Equipo:** `2` · **Caso:** Conversión de Audio a Texto (Speech-to-Text, STT)  
**Licencia:** Open Source / Gratuita · **Modo de ejecución:** 100% Offline (sin internet ni servidor)

---

## Descripción de la aplicación

Aplicación de escritorio nativa desarrollada en **Python** con **Tkinter** y la librería Open Source **faster-whisper**, diseñada para convertir archivos de audio y grabaciones de voz desde micrófono en texto escrito de forma **100% offline, gratuita y privada**, sin depender de servidores web, navegadores ni servicios en la nube.

El proyecto empaqueta localmente los pesos del modelo neuronal **Whisper `large-v3-turbo`** en formato optimizado **CTranslate2** (`models/faster-whisper-large-v3-turbo/`) junto con el detector de actividad de voz **Silero VAD v6** incluido en `faster-whisper`. Al ejecutarse directamente como ventana nativa en Windows, la interfaz gráfica invoca de forma directa las funciones del motor de inteligencia artificial en la misma memoria del proceso Python.

### Funcionalidades principales

- **Aplicación de escritorio nativa sin servidor:** Se ejecuta directamente como ventana de Windows con **Tkinter** (sin Flask, sin puertos abiertos ni navegador).
- **Operación estrictamente offline:** Configura `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` y `local_files_only=True`, garantizando cero peticiones a internet durante la carga y la inferencia.
- **Interfaz minimalista en tema claro:** Diseño limpio con encabezado descriptivo (`Conversor de Audio a Texto`), sin controles técnicos visibles ni ruido visual.
- **Tres fuentes de entrada de audio:**
  1. **Archivo:** selección mediante explorador nativo de Windows (`.mp3`, `.wav`, `.ogg`, `.m4a`, `.flac`, `.webm`, `.opus`, `.aac`).
  2. **Micrófono:** grabación directa desde el micrófono del equipo con `sounddevice` (16 kHz mono), temporizador y visualizador de barras de audio en vivo sobre `tk.Canvas`.
  3. **Ejemplos:** audios locales precargados en `sample_audios/` listos para seleccionar y probar de inmediato.
- **Configuración óptima automática en segundo plano:** Al presionar **Transcribir audio**, un hilo en segundo plano (`threading.Thread`) ejecuta el motor sin congelar la ventana aplicando la configuración recomendada para español (`language="es"`, `compute_type="int8"`, `beam_size=5`, `vad_filter=True` con Silero VAD y `condition_on_previous_text=False`).
- **Salida clara y respaldo automático:** Muestra el texto completo y los segmentos con marcas de tiempo `[inicio -> fin]` en la ventana, y guarda automáticamente copias en **`.txt`** y subtítulos **`.srt`** dentro de la carpeta `outputs/`.
- **Modo CLI complementario:** Se incluye `test.py` para ejecutar transcripciones directamente desde PowerShell utilizando el mismo motor offline.

### Estructura del proyecto

```text
STT/
├── app.py                              # Aplicación de escritorio nativa (Tkinter + sounddevice)
├── stt_engine.py                       # Motor STT modular 100% offline
├── download_model.py                   # Descarga única del modelo local (al clonar desde GitHub)
├── test.py                             # Script CLI de prueba 100% offline
├── requirements.txt                    # Dependencias Python con versiones exactas
├── README.md                           # Documentación técnica del proyecto
├── Presentacion_7A-TIID-Equipo2.pdf    # Diapositivas de exposición del caso
├── models/
│   └── faster-whisper-large-v3-turbo/  # Pesos del modelo offline (CTranslate2)
│       ├── config.json
│       ├── model.bin
│       ├── preprocessor_config.json
│       ├── tokenizer.json
│       └── vocabulary.json
├── sample_audios/                      # Audios MP3 de prueba
│   ├── audio1.mp3
│   ├── audio2.mp3
│   ├── audio3.mp3
│   └── audio4.mp3
└── outputs/                            # Transcripciones exportadas (.txt y .srt)
```

---

## Herramientas, librerías y frameworks empleados

Todas las herramientas empleadas son **Open Source**, **gratuitas** y operan **sin internet** una vez instaladas:

| Herramienta / Librería | Versión | Licencia | Para qué se usó |
| :--- | :---: | :---: | :--- |
| **Python** | `3.13.7` | PSF | Lenguaje base de la aplicación de escritorio, motor de inferencia y utilidades de exportación. |
| **Tkinter (`tkinter` / `ttk`)** | `8.6` (integrado) | PSF | Interfaz gráfica de escritorio nativa en Windows (tema claro minimalista, pestañas, canvas de onda y diálogos de archivos) sin servidor web. |
| **faster-whisper** | `1.2.1` | MIT | Librería principal de Reconocimiento Automático del Habla (STT); reimplementación rápida de OpenAI Whisper sobre CTranslate2. |
| **CTranslate2 (`ctranslate2`)** | `4.9.1` | MIT | Motor de inferencia en C++ para modelos Transformer con soporte de cuantización (`int8`, `float32`) en CPU/GPU. |
| **ONNX Runtime (`onnxruntime`)** | `1.31.1` | MIT | Ejecución local del modelo **Silero VAD v6** (`silero_vad_v6.onnx`) para detección de actividad de voz y eliminación de silencios. |
| **PyAV (`av`)** | `13.1.0` | BSD-3-Clause | Decodificación directa de audio (MP3, WAV, OGG, WEBM, M4A, FLAC) a PCM 16 kHz mono usando bibliotecas FFmpeg empaquetadas sin requerir FFmpeg externo en Windows. |
| **sounddevice** | `0.5.6` | MIT | Captura de audio en tiempo real desde el micrófono en escritorio (`InputStream` a 16 kHz mono). |
| **Tokenizers (`tokenizers`)** | `0.23.3` | Apache-2.0 | Decodificación rápida de tokens BPE del vocabulario multilingüe de Whisper (`tokenizer.json`). |
| **Hugging Face Hub (`huggingface_hub`)** | `2.5.0` | Apache-2.0 | Resolución local de rutas de modelo con `local_files_only=True` y `HF_HUB_OFFLINE=1` (sin descargas). |
| **NumPy (`numpy`)** | `2.5.3` | BSD-3-Clause | Procesamiento numérico de arreglos de audio PCM, cálculo de nivel RMS para el visualizador y espectrogramas Log-Mel. |
| **wave / threading** | Biblioteca estándar | PSF | Escritura de grabaciones del micrófono a formato WAV 16-bit y ejecución asíncrona en segundo plano sin congelar la interfaz Tkinter. |
| **Modelo `faster-whisper-large-v3-turbo`** | `v3-turbo` (CTranslate2) | MIT | Modelo acústico-lingüístico Transformer (809M parámetros: 32 capas Encoder, 4 capas Decoder, 128 bandas Mel) almacenado localmente en `models/`. |

---

## Proceso de conversión de Audio a Texto (STT)

El proceso de conversión transforma una señal sonora en texto estructurado con marcas de tiempo mediante un pipeline de **6 etapas ejecutadas 100% en local dentro de un solo proceso Python**:

### Diagrama de arquitectura de escritorio (Sin servidor, 100% Offline)

```mermaid
flowchart LR
    subgraph GUI["Aplicación de Escritorio Tkinter (app.py)"]
        A1["Archivo Local<br/>(filedialog Windows)"]
        A2["Micrófono Nativo<br/>(sounddevice + Canvas)"]
        A3["Audios de Ejemplo<br/>(sample_audios/)"]
        A4["Hilo Worker<br/>(threading.Thread)"]
    end

    subgraph Motor["Motor STT Local (stt_engine.py)"]
        C1["PyAV: Decodificación<br/>PCM 16 kHz Mono"]
        C2["Silero VAD (ONNX)<br/>Filtro de Silencios"]
        C3["Whisper large-v3-turbo<br/>(CTranslate2 Local)"]
        C4["Exportación UTF-8<br/>(outputs/*.txt y .srt)"]
    end

    A1 --> A4
    A2 --> A4
    A3 --> A4
    A4 --> C1 --> C2 --> C3 --> C4
    C3 -->|"root.after()"| GUI
```

### Diagrama del pipeline interno de conversión (Audio → Texto)

```mermaid
flowchart TD
    S0(["1. Entrada de Audio<br/>Archivo, Micrófono WAV o Ejemplo"]) --> S1["2. Decodificación y Remuestreo (PyAV)<br/>Señal PCM float32 · 16 kHz · 1 canal (mono)"]
    S1 --> S2["3. Detección de Actividad de Voz (Silero VAD)<br/>Elimina silencios largos y evita alucinaciones"]
    S2 --> S3["4. Extracción de Características Acústicas<br/>STFT (ventana 25 ms, salto 10 ms) → Espectrograma Log-Mel (128 bandas)"]
    S3 --> S4["5. Codificador Transformer (Encoder)<br/>2 capas Conv1D + 32 bloques Self-Attention → Vectores de contexto"]
    S4 --> S5["6. Decodificador Autoregresivo (Decoder)<br/>4 bloques Cross-Attention + Beam Search (beam_size=5)"]
    S5 --> S6["7. Destokenización BPE y Alineación<br/>Texto UTF-8 con marcas de tiempo [inicio → fin]"]
    S6 --> S7(["8. Salida en Ventana Tkinter<br/>Texto + Segmentos + Respaldo .TXT y .SRT"])
```

### Descripción paso a paso y funciones principales

A continuación se detallan las funciones implementadas en `stt_engine.py` y `app.py` para cada etapa del proceso:

#### Etapa 1: Validación y carga offline del modelo local

Antes de realizar cualquier inferencia, `validate_local_model` comprueba que existan los archivos del modelo en disco (`config.json`, `model.bin`, `tokenizer.json`), y `load_whisper_model` instancia `WhisperModel` con `local_files_only=True` y almacenamiento en caché en memoria para evitar recargas repetitivas:

```python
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
```

#### Etapa 2: Captura de micrófono (WAV) e inspección de audio (PyAV)

`save_pcm_to_wav` convierte la grabación del micrófono capturada por `sounddevice` en un archivo WAV PCM de 16 bits a 16 kHz mono, y `decode_and_inspect_audio` valida pistas y metadatos de cualquier formato soportado usando PyAV:

```python
def save_pcm_to_wav(frames: List[np.ndarray], sample_rate: int, wav_path: Path) -> Path:
    """Guarda bloques de audio PCM float32 grabados del micrófono en formato WAV 16-bit."""
    if not frames:
        raise ValueError("No se capturó audio desde el micrófono.")
    audio_data = np.concatenate(frames, axis=0)
    audio_int16 = np.clip(audio_data * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())
    return wav_path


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
```

#### Etapa 3: Inferencia STT (Silero VAD + Espectrograma Log-Mel + Transformer + Beam Search)

`transcribe_audio` ejecuta la transcripción completa: remuestrea a 16 kHz mono, aplica el filtro `vad_filter` (Silero VAD en ONNX Runtime), calcula el espectrograma Log-Mel de 128 bandas, ejecuta el Encoder/Decoder de Whisper con búsqueda por haz (`beam_size=5`) y consolida los segmentos con marcas temporales:

```python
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
```

#### Etapa 4: Formateo, exportación y orquestación en escritorio (`app.py`)

Las funciones `format_timestamp_srt`, `export_transcription` y `run_transcription_job` ejecutan el trabajo en segundo plano desde Tkinter con los parámetros óptimos y guardan automáticamente los archivos `.txt` y `.srt` en UTF-8:

```python
def format_timestamp_srt(seconds: float) -> str:
    """Convierte segundos decimales al formato estándar de subtítulos SRT (HH:MM:SS,mmm)."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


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


def run_transcription_job(audio_path: Path, source_label: str) -> dict:
    """Ejecuta el motor STT local con la configuración óptima y respalda .txt/.srt."""
    model = load_whisper_model(
        model_dir=DEFAULT_MODEL_DIR,
        device="cpu",
        compute_type=OPTIMAL_CONFIG["compute_type"],
    )
    result = transcribe_audio(
        audio_path=audio_path,
        model=model,
        language=OPTIMAL_CONFIG["language"],
        beam_size=OPTIMAL_CONFIG["beam_size"],
        vad_filter=OPTIMAL_CONFIG["vad_filter"],
        condition_on_previous_text=OPTIMAL_CONFIG["condition_on_previous_text"],
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{Path(source_label).stem}_{timestamp}"
    export_transcription(result, OUTPUT_DIR, stem)
    return result
```

---

## Ejecución y uso de la aplicación

### Requisitos previos

- **Windows** con **Python 3.10 o superior** (probado en Python `3.13.7`; Tkinter ya viene incluido con Python).
- **Memoria RAM recomendada:** al menos 4 GB libres para cargar el modelo `large-v3-turbo` en CPU con precisión `int8`.
- **No se requiere conexión a internet** para ejecutar la aplicación (el modelo `models/faster-whisper-large-v3-turbo/` ya está incluido en el proyecto).

### Paso 1: Obtener el proyecto e instalar dependencias (Windows)

Clona el repositorio (o descomprime `7A-TIID-Equipo2_v1.zip`), abre **PowerShell** o **Símbolo del sistema (CMD)** dentro de la carpeta del proyecto e instala las librerías:

```powershell
# (Opcional recomendado) Crear y activar un entorno virtual en Windows
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Instalar librerías del proyecto
pip install -r requirements.txt
```

### Paso 2: Descargar el modelo local (solo si clonaste desde GitHub)

Por el límite de tamaño de archivos de GitHub (`100 MB`), los pesos del modelo (`model.bin`, `~1.54 GB`) no se alojan en el repositorio.

> **Nota:** Si descargaste el comprimido `7A-TIID-Equipo2_v1.zip`, el modelo **ya viene incluido** en `models/faster-whisper-large-v3-turbo/` y puedes omitir este paso.

Si clonaste el repositorio desde GitHub, ejecuta **una única vez** el script de descarga:

```powershell
python download_model.py
```

Esto descargará automáticamente el modelo `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (formato CTranslate2) dentro de `models/faster-whisper-large-v3-turbo/`:
- `config.json`
- `model.bin`
- `preprocessor_config.json`
- `tokenizer.json`
- `vocabulary.json`

Una vez completada esta descarga, **ya no se requiere conexión a internet** para volver a usar la aplicación.

### Paso 3: Abrir la aplicación de escritorio

```powershell
python app.py
```

1. Se abrirá directamente la ventana nativa **Conversor de Audio a Texto** en Windows (no abre navegador ni inicia servidor).
2. Puedes desconectar Wi-Fi / Ethernet: el reconocimiento de voz se ejecuta completamente en tu equipo.

### Paso 4: Cómo utilizar la aplicación

1. **Elige una fuente de audio (panel izquierdo `Audio`):**
   - **Archivo:** haz clic en **"Examinar equipo"** para seleccionar un audio (`.mp3`, `.wav`, `.ogg`, `.m4a`, `.flac`, `.webm`).
   - **Micrófono:** presiona **"Iniciar grabación"**, habla frente al micrófono observando el visualizador en vivo y presiona **"Detener"**.
   - **Ejemplos:** selecciona cualquiera de los audios precargados en la lista.
2. **Inicia la conversión:** haz clic en **"Transcribir audio"**. El motor aplica automáticamente la configuración óptima en segundo plano (español, `INT8`, `beam_size=5` y filtro Silero VAD).
3. **Consulta el resultado (panel derecho `Transcripción`):**
   - Lee el texto completo y los segmentos con marcas de tiempo `[inicio -> fin]`.
   - Automáticamente se guarda un respaldo en `.txt` y `.srt` dentro de la carpeta `outputs/`.

### Alternativa: Ejecución por consola (CLI)

Si prefieres ejecutar la transcripción directamente desde PowerShell:

```powershell
python test.py
```

Esto procesará el audio de prueba con el modelo local y generará `outputs/transcripcion.txt` y `outputs/transcripcion.srt`.
