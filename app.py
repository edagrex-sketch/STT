"""Aplicación de Escritorio en Python (Tkinter) para Conversión de Audio a Texto.

Interfaz gráfica nativa en tema claro que utiliza directamente el motor local
`stt_engine.py` (`faster-whisper`) sin servidor web ni navegador.
"""

from __future__ import annotations

import ctypes
import os
import tempfile
import threading
import wave
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import filedialog, ttk

from stt_engine import (
    BASE_DIR,
    DEFAULT_MODEL_DIR,
    SUPPORTED_EXTENSIONS,
    export_transcription,
    load_whisper_model,
    transcribe_audio,
    validate_local_model,
)

SAMPLE_DIR = BASE_DIR / "sample_audios"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Configuración óptima aplicada automáticamente en segundo plano
OPTIMAL_CONFIG = {
    "language": "es",
    "compute_type": "int8",
    "beam_size": 5,
    "vad_filter": True,
    "condition_on_previous_text": False,
}

# Paleta de colores (solo tema claro minimalista)
COLORS = {
    "bg": "#f8fafc",
    "surface": "#ffffff",
    "surface_alt": "#f1f5f9",
    "border": "#e2e8f0",
    "text": "#0f172a",
    "muted": "#64748b",
    "accent": "#2563eb",
    "accent_hover": "#1d4ed8",
    "accent_soft": "#eff6ff",
    "danger": "#dc2626",
    "danger_soft": "#fef2f2",
    "danger_border": "#fecaca",
}


VIRTUAL_MIC_KEYWORDS = (
    "wo mic",
    "steam streaming",
    "sharing audio",
    "camo",
    "vb-audio",
    "cable output",
    "virtual",
    "mezcla estéreo",
    "stereo mix",
    "asignador de sonido",
    "controlador primario",
)


def list_usable_microphones() -> List[dict]:
    """Lista los micrófonos disponibles priorizando hardware físico (ej. Realtek) sobre virtuales."""
    try:
        hostapis = sd.query_hostapis()
        devices = sd.query_devices()
    except Exception:  # noqa: BLE001
        return []

    # Preferir DirectSound (muestra nombres completos en Windows) y luego MME/WASAPI
    preferred_apis = ("Windows DirectSound", "MME", "Windows WASAPI")
    best_by_api: List[dict] = []
    for api_name in preferred_apis:
        matching = []
        for idx, dev in enumerate(devices):
            if dev.get("max_input_channels", 0) <= 0:
                continue
            ha_name = hostapis[dev["hostapi"]]["name"]
            if ha_name != api_name:
                continue
            name = str(dev.get("name", "")).strip()
            lower = name.lower()
            is_virtual = any(kw in lower for kw in VIRTUAL_MIC_KEYWORDS)
            is_realtek = "realtek" in lower or "array" in lower or "varios micrófonos" in lower
            matching.append(
                {
                    "index": idx,
                    "name": name,
                    "samplerate": int(dev.get("default_samplerate") or 44100),
                    "is_virtual": is_virtual,
                    "priority": (0 if (is_realtek and not is_virtual) else 1 if not is_virtual else 2),
                }
            )
        if matching:
            best_by_api = matching
            break

    best_by_api.sort(key=lambda item: (item["priority"], item["index"]))
    return best_by_api


def enable_windows_hidpi() -> None:
    """Activa DPI-awareness en Windows para fuentes nítidas en pantallas modernas."""
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass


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


class AudioToTextApp:
    """Ventana principal de escritorio (Tkinter) para Conversor de Audio a Texto."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Conversor de Audio a Texto")
        self.root.geometry("980x620")
        self.root.minsize(820, 520)
        self.root.configure(bg=COLORS["bg"])

        # Estado interno
        self.active_tab = "upload"
        self.selected_file: Optional[Path] = None
        self.selected_sample: Optional[Path] = None
        self.recorded_wav: Optional[Path] = None
        self.is_recording = False
        self.is_transcribing = False
        self.has_result = False

        # Grabación de micrófono (sounddevice)
        self.microphones: List[dict] = list_usable_microphones()
        self.selected_mic: Optional[dict] = self.microphones[0] if self.microphones else None
        self.sample_rate = self.selected_mic["samplerate"] if self.selected_mic else 44100
        self.record_frames: List[np.ndarray] = []
        self.record_stream: Optional[sd.InputStream] = None
        self.record_seconds = 0
        self.record_timer_id: Optional[str] = None
        self.wave_timer_id: Optional[str] = None
        self.latest_level = 0.0
        self.level_history: List[float] = [0.0] * 48

        self._configure_styles()
        self._build_ui()
        self._load_samples()
        self._check_model_ready()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Clean.Horizontal.TProgressbar",
            troughcolor=COLORS["surface_alt"],
            background=COLORS["accent"],
            bordercolor=COLORS["border"],
            lightcolor=COLORS["accent"],
            darkcolor=COLORS["accent"],
            thickness=6,
        )

    def _build_ui(self) -> None:
        shell = tk.Frame(self.root, bg=COLORS["bg"])
        shell.pack(fill="both", expand=True, padx=24, pady=22)

        # Encabezado simple con título y librería
        header = tk.Frame(shell, bg=COLORS["bg"])
        header.pack(fill="x", pady=(0, 18))

        tk.Label(
            header,
            text="Conversor de Audio a Texto",
            font=("Segoe UI", 18, "bold"),
            fg=COLORS["text"],
            bg=COLORS["bg"],
            anchor="w",
        ).pack(anchor="w")

        sub_row = tk.Frame(header, bg=COLORS["bg"])
        sub_row.pack(anchor="w", pady=(2, 0))
        tk.Label(
            sub_row,
            text="Transcripción automática de voz con ",
            font=("Segoe UI", 10),
            fg=COLORS["muted"],
            bg=COLORS["bg"],
        ).pack(side="left")
        tk.Label(
            sub_row,
            text="faster-whisper",
            font=("Segoe UI", 10, "bold"),
            fg=COLORS["accent"],
            bg=COLORS["bg"],
        ).pack(side="left")
        tk.Label(
            sub_row,
            text=" en Python",
            font=("Segoe UI", 10),
            fg=COLORS["muted"],
            bg=COLORS["bg"],
        ).pack(side="left")

        # Cuadrícula principal de 2 columnas
        grid = tk.Frame(shell, bg=COLORS["bg"])
        grid.pack(fill="both", expand=True)
        grid.columnconfigure(0, weight=4, minsize=340)
        grid.columnconfigure(1, weight=6, minsize=400)
        grid.rowconfigure(0, weight=1)

        # --- Panel izquierdo: Audio ---
        left_card = tk.Frame(
            grid,
            bg=COLORS["surface"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=18,
            pady=18,
        )
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 16))

        left_top = tk.Frame(left_card, bg=COLORS["surface"])
        left_top.pack(fill="x", pady=(0, 14))

        tk.Label(
            left_top,
            text="Audio",
            font=("Segoe UI", 12, "bold"),
            fg=COLORS["text"],
            bg=COLORS["surface"],
        ).pack(side="left")

        # Pestañas segmentadas limpias
        tabs_bar = tk.Frame(left_top, bg=COLORS["surface_alt"], padx=3, pady=3)
        tabs_bar.pack(side="right")

        self.tab_buttons: dict[str, tk.Button] = {}
        for key, label in [("upload", "Archivo"), ("record", "Micrófono"), ("samples", "Ejemplos")]:
            btn = tk.Button(
                tabs_bar,
                text=label,
                font=("Segoe UI", 9, "bold" if key == "upload" else "normal"),
                bd=0,
                relief="flat",
                padx=10,
                pady=4,
                cursor="hand2",
                command=lambda k=key: self._switch_tab(k),
            )
            btn.pack(side="left", padx=1)
            self.tab_buttons[key] = btn

        # Contenedor dinámico de pestañas
        self.tab_container = tk.Frame(left_card, bg=COLORS["surface"])
        self.tab_container.pack(fill="both", expand=True)

        self._build_upload_tab()
        self._build_record_tab()
        self._build_samples_tab()

        # Botón principal de acción
        self.transcribe_btn = tk.Button(
            left_card,
            text="Transcribir audio",
            font=("Segoe UI", 10, "bold"),
            bg=COLORS["accent"],
            fg="#ffffff",
            activebackground=COLORS["accent_hover"],
            activeforeground="#ffffff",
            disabledforeground="#dbeafe",
            bd=0,
            relief="flat",
            pady=10,
            cursor="hand2",
            state="disabled",
            command=self._start_transcription,
        )
        self.transcribe_btn.pack(fill="x", pady=(14, 0))

        # Mensaje de error (oculto por defecto)
        self.error_label = tk.Label(
            left_card,
            text="",
            font=("Segoe UI", 9),
            fg=COLORS["danger"],
            bg=COLORS["danger_soft"],
            highlightbackground=COLORS["danger_border"],
            highlightthickness=1,
            wraplength=310,
            justify="left",
            padx=10,
            pady=7,
        )
        self._switch_tab("upload")

        # --- Panel derecho: Transcripción ---
        right_card = tk.Frame(
            grid,
            bg=COLORS["surface"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=18,
            pady=18,
        )
        right_card.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right_card,
            text="Transcripción",
            font=("Segoe UI", 12, "bold"),
            fg=COLORS["text"],
            bg=COLORS["surface"],
            anchor="w",
        ).pack(fill="x", pady=(0, 14))

        self.output_body = tk.Frame(right_card, bg=COLORS["surface"])
        self.output_body.pack(fill="both", expand=True)

        # Estado vacío
        self.empty_frame = tk.Frame(
            self.output_body,
            bg=COLORS["bg"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        tk.Label(
            self.empty_frame,
            text="Selecciona un archivo, graba tu voz o elige un ejemplo para comenzar.",
            font=("Segoe UI", 10),
            fg=COLORS["muted"],
            bg=COLORS["bg"],
            wraplength=380,
            justify="center",
        ).pack(expand=True, padx=24, pady=40)
        self.empty_frame.pack(fill="both", expand=True)

        # Estado cargando
        self.loading_frame = tk.Frame(
            self.output_body,
            bg=COLORS["bg"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        load_inner = tk.Frame(self.loading_frame, bg=COLORS["bg"])
        load_inner.pack(expand=True)
        self.progress = ttk.Progressbar(
            load_inner,
            mode="indeterminate",
            length=220,
            style="Clean.Horizontal.TProgressbar",
        )
        self.progress.pack(pady=(0, 12))
        tk.Label(
            load_inner,
            text="Transcribiendo audio...",
            font=("Segoe UI", 10),
            fg=COLORS["muted"],
            bg=COLORS["bg"],
        ).pack()

        # Contenedor de resultado
        self.result_frame = tk.Frame(self.output_body, bg=COLORS["surface"])

        text_box_wrap = tk.Frame(
            self.result_frame,
            bg=COLORS["bg"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        text_box_wrap.pack(fill="both", expand=True)

        self.result_text = tk.Text(
            text_box_wrap,
            font=("Segoe UI", 11),
            bg=COLORS["bg"],
            fg=COLORS["text"],
            bd=0,
            wrap="word",
            padx=12,
            pady=12,
            height=9,
            relief="flat",
        )
        text_scroll = ttk.Scrollbar(text_box_wrap, orient="vertical", command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=text_scroll.set, state="disabled")
        text_scroll.pack(side="right", fill="y")
        self.result_text.pack(side="left", fill="both", expand=True)

        # Lista de segmentos con marcas de tiempo
        self.segments_container = tk.Frame(self.result_frame, bg=COLORS["surface"])
        self.segments_container.pack(fill="x", pady=(12, 0))

        self.segments_text = tk.Text(
            self.segments_container,
            font=("Consolas", 9),
            bg=COLORS["bg"],
            fg=COLORS["text"],
            bd=0,
            wrap="word",
            padx=10,
            pady=8,
            height=6,
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            relief="flat",
        )
        self.segments_text.tag_configure("time", foreground=COLORS["accent"], font=("Consolas", 9, "bold"))
        self.segments_text.tag_configure("body", foreground=COLORS["text"], font=("Segoe UI", 10))
        seg_scroll = ttk.Scrollbar(self.segments_container, orient="vertical", command=self.segments_text.yview)
        self.segments_text.configure(yscrollcommand=seg_scroll.set, state="disabled")
        seg_scroll.pack(side="right", fill="y")
        self.segments_text.pack(side="left", fill="both", expand=True)

    def _build_upload_tab(self) -> None:
        self.upload_frame = tk.Frame(self.tab_container, bg=COLORS["surface"])

        drop_box = tk.Frame(
            self.upload_frame,
            bg=COLORS["bg"],
            highlightbackground="#cbd5e1",
            highlightthickness=1,
            padx=16,
            pady=28,
            cursor="hand2",
        )
        drop_box.pack(fill="x")
        drop_box.bind("<Button-1>", lambda _e: self._choose_audio_file())

        lbl1 = tk.Label(
            drop_box,
            text="Haz clic para seleccionar un archivo de audio",
            font=("Segoe UI", 10, "bold"),
            fg=COLORS["text"],
            bg=COLORS["bg"],
            cursor="hand2",
        )
        lbl1.pack()
        lbl1.bind("<Button-1>", lambda _e: self._choose_audio_file())

        lbl2 = tk.Label(
            drop_box,
            text="MP3, WAV, OGG, M4A, FLAC, WEBM",
            font=("Segoe UI", 9),
            fg=COLORS["muted"],
            bg=COLORS["bg"],
            cursor="hand2",
        )
        lbl2.pack(pady=(4, 12))
        lbl2.bind("<Button-1>", lambda _e: self._choose_audio_file())

        tk.Button(
            drop_box,
            text="Examinar equipo",
            font=("Segoe UI", 9, "bold"),
            bg=COLORS["surface"],
            fg=COLORS["accent"],
            activebackground=COLORS["accent_soft"],
            activeforeground=COLORS["accent"],
            bd=1,
            relief="solid",
            highlightbackground=COLORS["border"],
            padx=14,
            pady=5,
            cursor="hand2",
            command=self._choose_audio_file,
        ).pack()

        # Tarjeta de archivo elegido
        self.file_card = tk.Frame(
            self.upload_frame,
            bg=COLORS["bg"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        info_col = tk.Frame(self.file_card, bg=COLORS["bg"])
        info_col.pack(side="left", fill="x", expand=True)

        self.file_name_lbl = tk.Label(
            info_col,
            text="",
            font=("Segoe UI", 10, "bold"),
            fg=COLORS["text"],
            bg=COLORS["bg"],
            anchor="w",
        )
        self.file_name_lbl.pack(fill="x")

        self.file_size_lbl = tk.Label(
            info_col,
            text="",
            font=("Segoe UI", 9),
            fg=COLORS["muted"],
            bg=COLORS["bg"],
            anchor="w",
        )
        self.file_size_lbl.pack(fill="x")

        tk.Button(
            self.file_card,
            text="Quitar",
            font=("Segoe UI", 9),
            bg=COLORS["surface"],
            fg=COLORS["text"],
            bd=1,
            relief="solid",
            padx=10,
            pady=3,
            cursor="hand2",
            command=self._clear_selected_file,
        ).pack(side="right")

    def _build_record_tab(self) -> None:
        self.record_frame = tk.Frame(self.tab_container, bg=COLORS["surface"])

        rec_box = tk.Frame(
            self.record_frame,
            bg=COLORS["bg"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
            padx=14,
            pady=14,
        )
        rec_box.pack(fill="x")

        self.wave_canvas = tk.Canvas(
            rec_box,
            height=84,
            bg=COLORS["surface"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        self.wave_canvas.pack(fill="x", pady=(0, 12))
        self.wave_canvas.bind("<Configure>", lambda _e: self._draw_waveform())

        ctrl_row = tk.Frame(rec_box, bg=COLORS["bg"])
        ctrl_row.pack(fill="x")

        self.record_btn = tk.Button(
            ctrl_row,
            text="● Iniciar grabación",
            font=("Segoe UI", 10, "bold"),
            bg=COLORS["danger_soft"],
            fg=COLORS["danger"],
            activebackground=COLORS["danger"],
            activeforeground="#ffffff",
            bd=1,
            relief="solid",
            padx=14,
            pady=6,
            cursor="hand2",
            command=self._toggle_recording,
        )
        self.record_btn.pack(side="left")

        self.timer_lbl = tk.Label(
            ctrl_row,
            text="00:00",
            font=("Consolas", 11, "bold"),
            fg=COLORS["text"],
            bg=COLORS["bg"],
        )
        self.timer_lbl.pack(side="right")

        self.record_hint_lbl = tk.Label(
            rec_box,
            text="Graba directamente desde tu micrófono.",
            font=("Segoe UI", 9),
            fg=COLORS["muted"],
            bg=COLORS["bg"],
            anchor="w",
        )
        self.record_hint_lbl.pack(fill="x", pady=(10, 0))

        # Selector discreto de micrófono (preseleccionado en el micrófono físico que funciona)
        if self.microphones:
            mic_row = tk.Frame(rec_box, bg=COLORS["bg"])
            mic_row.pack(fill="x", pady=(10, 0))
            tk.Label(
                mic_row,
                text="Dispositivo:",
                font=("Segoe UI", 9),
                fg=COLORS["muted"],
                bg=COLORS["bg"],
            ).pack(side="left", padx=(0, 8))

            self.mic_var = tk.StringVar(value=self.microphones[0]["name"])
            self.mic_combo = ttk.Combobox(
                mic_row,
                textvariable=self.mic_var,
                values=[m["name"] for m in self.microphones],
                state="readonly",
                font=("Segoe UI", 9),
            )
            self.mic_combo.pack(side="left", fill="x", expand=True)
            self.mic_combo.bind("<<ComboboxSelected>>", self._on_mic_changed)

    def _build_samples_tab(self) -> None:
        self.samples_frame = tk.Frame(self.tab_container, bg=COLORS["surface"])

        tk.Label(
            self.samples_frame,
            text="Selecciona un audio de ejemplo:",
            font=("Segoe UI", 9),
            fg=COLORS["muted"],
            bg=COLORS["surface"],
            anchor="w",
        ).pack(fill="x", pady=(0, 8))

        list_wrap = tk.Frame(
            self.samples_frame,
            bg=COLORS["bg"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        list_wrap.pack(fill="both", expand=True)

        self.samples_listbox = tk.Listbox(
            list_wrap,
            font=("Segoe UI", 10),
            bg=COLORS["bg"],
            fg=COLORS["text"],
            selectbackground=COLORS["accent"],
            selectforeground="#ffffff",
            activestyle="none",
            bd=0,
            highlightthickness=0,
            height=8,
            cursor="hand2",
        )
        self.samples_listbox.pack(fill="both", expand=True, padx=8, pady=8)
        self.samples_listbox.bind("<<ListboxSelect>>", self._on_sample_selected)
        self.sample_paths: List[Path] = []

    def _switch_tab(self, key: str) -> None:
        self.active_tab = key
        for frame in (self.upload_frame, self.record_frame, self.samples_frame):
            frame.pack_forget()

        if key == "upload":
            self.upload_frame.pack(fill="both", expand=True)
        elif key == "record":
            self.record_frame.pack(fill="both", expand=True)
            self._draw_waveform()
        else:
            self.samples_frame.pack(fill="both", expand=True)

        for k, btn in self.tab_buttons.items():
            if k == key:
                btn.configure(bg=COLORS["surface"], fg=COLORS["text"], font=("Segoe UI", 9, "bold"))
            else:
                btn.configure(bg=COLORS["surface_alt"], fg=COLORS["muted"], font=("Segoe UI", 9))

        self._clear_error()
        self._update_transcribe_state()

    def _load_samples(self) -> None:
        self.sample_paths.clear()
        self.samples_listbox.delete(0, "end")
        if not SAMPLE_DIR.is_dir():
            return
        for path in sorted(SAMPLE_DIR.iterdir(), key=lambda p: p.name.lower()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                size_kb = path.stat().st_size / 1024
                self.sample_paths.append(path)
                self.samples_listbox.insert("end", f"  {path.name}   ({size_kb:.1f} KB)")

    def _check_model_ready(self) -> None:
        status = validate_local_model(DEFAULT_MODEL_DIR)
        if not status["ready"]:
            self._show_error("No se encontraron todos los archivos del modelo en models/.")

    def _choose_audio_file(self) -> None:
        exts = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
        chosen = filedialog.askopenfilename(
            title="Seleccionar archivo de audio",
            filetypes=[("Archivos de audio", exts), ("Todos los archivos", "*.*")],
        )
        if not chosen:
            return
        path = Path(chosen)
        self.selected_file = path
        size_kb = path.stat().st_size / 1024
        size_str = f"{size_kb:.1f} KB" if size_kb < 1024 else f"{size_kb / 1024:.2f} MB"
        self.file_name_lbl.configure(text=path.name)
        self.file_size_lbl.configure(text=size_str)
        self.file_card.pack(fill="x", pady=(12, 0))
        self._clear_error()
        self._update_transcribe_state()

    def _clear_selected_file(self) -> None:
        self.selected_file = None
        self.file_card.pack_forget()
        self._update_transcribe_state()

    def _on_sample_selected(self, _event: tk.Event) -> None:
        sel = self.samples_listbox.curselection()
        if not sel:
            self.selected_sample = None
        else:
            self.selected_sample = self.sample_paths[sel[0]]
        self._clear_error()
        self._update_transcribe_state()

    def _on_mic_changed(self, _event: tk.Event) -> None:
        idx = self.mic_combo.current()
        if 0 <= idx < len(self.microphones):
            self.selected_mic = self.microphones[idx]
            self.sample_rate = self.selected_mic["samplerate"]

    def _toggle_recording(self) -> None:
        if self.is_recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _audio_callback(self, indata: np.ndarray, _frames: int, _time_info, _status) -> None:
        self.record_frames.append(indata.copy())
        rms = float(np.sqrt(np.mean(np.square(indata))))
        self.latest_level = min(1.0, rms * 10.0)

    def _start_recording(self) -> None:
        self._clear_error()
        self._cleanup_recorded_wav()
        self.record_frames = []
        self.level_history = [0.0] * 48
        self.record_seconds = 0
        self.timer_lbl.configure(text="00:00")

        device_idx = self.selected_mic["index"] if self.selected_mic else None
        self.sample_rate = self.selected_mic["samplerate"] if self.selected_mic else 44100

        try:
            self.record_stream = sd.InputStream(
                device=device_idx,
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
            )
            self.record_stream.start()
        except Exception as exc:  # noqa: BLE001
            self._show_error(f"No se pudo acceder al micrófono: {exc}")
            return

        self.is_recording = True
        self.record_btn.configure(text="■ Detener", bg=COLORS["danger"], fg="#ffffff")
        self.record_hint_lbl.configure(text="Grabando...")
        self._update_transcribe_state()
        self._tick_timer()
        self._tick_waveform()

    def _stop_recording(self) -> None:
        if not self.is_recording:
            return
        self.is_recording = False
        if self.record_timer_id:
            self.root.after_cancel(self.record_timer_id)
            self.record_timer_id = None
        if self.wave_timer_id:
            self.root.after_cancel(self.wave_timer_id)
            self.wave_timer_id = None

        if self.record_stream:
            try:
                self.record_stream.stop()
                self.record_stream.close()
            except Exception:  # noqa: BLE001
                pass
            self.record_stream = None

        self.record_btn.configure(
            text="● Grabar de nuevo",
            bg=COLORS["danger_soft"],
            fg=COLORS["danger"],
        )

        try:
            fd, tmp_wav = tempfile.mkstemp(prefix="mic_", suffix=".wav")
            os.close(fd)
            self.recorded_wav = save_pcm_to_wav(self.record_frames, self.sample_rate, Path(tmp_wav))
            size_kb = self.recorded_wav.stat().st_size / 1024
            self.record_hint_lbl.configure(text=f"Grabación lista ({size_kb:.1f} KB).")
        except Exception as exc:  # noqa: BLE001
            self._show_error(f"No se pudo guardar la grabación: {exc}")
            self.record_hint_lbl.configure(text="Graba directamente desde tu micrófono.")

        self.latest_level = 0.0
        self.level_history = [0.0] * 48
        self._draw_waveform()
        self._update_transcribe_state()

    def _tick_timer(self) -> None:
        if not self.is_recording:
            return
        mins, secs = divmod(self.record_seconds, 60)
        self.timer_lbl.configure(text=f"{mins:02d}:{secs:02d}")
        self.record_seconds += 1
        self.record_timer_id = self.root.after(1000, self._tick_timer)

    def _tick_waveform(self) -> None:
        if not self.is_recording:
            return
        self.level_history.append(self.latest_level)
        self.level_history = self.level_history[-48:]
        self._draw_waveform()
        self.wave_timer_id = self.root.after(60, self._tick_waveform)

    def _draw_waveform(self) -> None:
        w = max(100, self.wave_canvas.winfo_width())
        h = max(60, self.wave_canvas.winfo_height())
        self.wave_canvas.delete("all")
        mid = h / 2

        if not self.is_recording:
            self.wave_canvas.create_line(12, mid, w - 12, mid, fill=COLORS["accent"], width=2)
            return

        n = len(self.level_history)
        step = (w - 24) / max(1, n)
        for i, lvl in enumerate(self.level_history):
            x = 12 + i * step + step / 2
            bar_h = max(3, lvl * (h - 22))
            self.wave_canvas.create_line(
                x,
                mid - bar_h / 2,
                x,
                mid + bar_h / 2,
                fill=COLORS["accent"],
                width=max(2, step * 0.55),
                capstyle="round",
            )

    def _update_transcribe_state(self) -> None:
        ready = False
        if self.active_tab == "upload":
            ready = self.selected_file is not None
        elif self.active_tab == "record":
            ready = self.recorded_wav is not None and not self.is_recording
        elif self.active_tab == "samples":
            ready = self.selected_sample is not None

        enabled = ready and not self.is_transcribing
        self.transcribe_btn.configure(
            state="normal" if enabled else "disabled",
            bg=COLORS["accent"] if enabled else "#93c5fd",
        )

    def _start_transcription(self) -> None:
        self._clear_error()
        audio_path: Optional[Path] = None
        source_label = "audio"

        if self.active_tab == "upload" and self.selected_file:
            audio_path = self.selected_file
            source_label = self.selected_file.name
        elif self.active_tab == "record" and self.recorded_wav:
            audio_path = self.recorded_wav
            source_label = "microfono.wav"
        elif self.active_tab == "samples" and self.selected_sample:
            audio_path = self.selected_sample
            source_label = self.selected_sample.name

        if not audio_path:
            self._show_error("Selecciona un audio antes de transcribir.")
            return

        self.is_transcribing = True
        self.transcribe_btn.configure(text="Transcribiendo...")
        self._update_transcribe_state()

        self.empty_frame.pack_forget()
        self.result_frame.pack_forget()
        self.loading_frame.pack(fill="both", expand=True)
        self.progress.start(12)

        worker = threading.Thread(
            target=self._transcription_worker,
            args=(audio_path, source_label),
            daemon=True,
        )
        worker.start()

    def _transcription_worker(self, audio_path: Path, source_label: str) -> None:
        try:
            result = run_transcription_job(audio_path, source_label)
            self.root.after(0, lambda: self._on_transcription_success(result))
        except Exception as exc:  # noqa: BLE001
            self.root.after(0, lambda err=str(exc): self._on_transcription_error(err))

    def _on_transcription_success(self, result: dict) -> None:
        self.progress.stop()
        self.loading_frame.pack_forget()
        self.is_transcribing = False
        self.has_result = True
        self.transcribe_btn.configure(text="Transcribir audio")
        self._update_transcribe_state()

        full_text = result.get("full_text") or "(No se detectó voz en el audio)"
        self.result_text.configure(state="normal")
        self.result_text.delete("1.0", "end")
        self.result_text.insert("1.0", full_text)
        self.result_text.configure(state="disabled")

        segments = result.get("segments") or []
        self.segments_text.configure(state="normal")
        self.segments_text.delete("1.0", "end")
        if segments:
            for seg in segments:
                self.segments_text.insert("end", f"[{seg['start']:.2f}s → {seg['end']:.2f}s]  ", "time")
                self.segments_text.insert("end", f"{seg['text']}\n", "body")
            self.segments_container.pack(fill="x", pady=(12, 0))
        else:
            self.segments_container.pack_forget()
        self.segments_text.configure(state="disabled")

        self.result_frame.pack(fill="both", expand=True)

    def _on_transcription_error(self, message: str) -> None:
        self.progress.stop()
        self.loading_frame.pack_forget()
        self.is_transcribing = False
        self.transcribe_btn.configure(text="Transcribir audio")
        self._update_transcribe_state()

        if self.has_result:
            self.result_frame.pack(fill="both", expand=True)
        else:
            self.empty_frame.pack(fill="both", expand=True)
        self._show_error(f"Error al transcribir: {message}")

    def _show_error(self, message: str) -> None:
        self.error_label.configure(text=message)
        self.error_label.pack(fill="x", pady=(10, 0))

    def _clear_error(self) -> None:
        self.error_label.configure(text="")
        self.error_label.pack_forget()

    def _cleanup_recorded_wav(self) -> None:
        if self.recorded_wav and self.recorded_wav.exists():
            try:
                self.recorded_wav.unlink()
            except OSError:
                pass
        self.recorded_wav = None

    def _on_close(self) -> None:
        if self.is_recording:
            self._stop_recording()
        self._cleanup_recorded_wav()
        self.root.destroy()


def main() -> None:
    """Inicia la aplicación de escritorio en Tkinter sin servidor web."""
    enable_windows_hidpi()
    root = tk.Tk()
    AudioToTextApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
