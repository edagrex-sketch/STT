# Transcripcion de Audio con Faster-Whisper (STT)

Este repositorio contiene un proyecto de prueba para reconocimiento automatico del habla (Speech-to-Text, STT) en idioma espanol utilizando la libreria `faster-whisper`, junto con archivos de audio de ejemplo y un archivo de salida con la transcripcion generada.

## Contenido del repositorio

- `test.py`: Script principal en Python que carga el modelo de Whisper, procesa un archivo de audio, muestra los segmentos transcritos en consola y guarda el resultado en un archivo de texto.
- `audio1.mp3`, `audio2.mp3`, `audio3.mp3`, `audio4.mp3`: Archivos de audio en formato MP3 utilizados como muestras de entrada para las pruebas de transcripcion.
- `transcripcion.txt`: Archivo de salida generado tras la ejecucion del script, donde se almacenan los fragmentos transcritos junto con sus marcas de tiempo.

## Como funciona `test.py`

El script realiza los siguientes pasos:

1. **Carga del modelo**: Inicializa `WhisperModel` con el modelo `large-v3-turbo`, configurado para ejecutarse en CPU (`device="cpu"`) con precision `float32` (`compute_type="float32"`).
2. **Transcripcion**: Procesa el archivo indicado en la variable `audio_path` (por defecto `"Audio3.mp3"`) aplicando los siguientes parametros:
   - `language="es"`: Fuerza la deteccion y transcripcion en espanol.
   - `beam_size=5`: Utiliza busqueda por haz (beam search) de tamano 5 para mejorar la precision del texto generado.
   - `vad_filter=True`: Activa el filtro de deteccion de actividad de voz (VAD) para omitir silencios y reducir alucinaciones.
   - `condition_on_previous_text=False`: Evita que el modelo dependa del texto previo entre segmentos, reduciendo repeticiones en audios largos o con pausas.
3. **Salida y almacenamiento**: Imprime el idioma detectado con su probabilidad, muestra cada segmento con formato `[inicio -> fin] texto` y guarda todas las lineas en `transcripcion.txt` con codificacion UTF-8.

## Requisitos

- Python 3.9 o superior.
- Libreria `faster-whisper`:

```bash
pip install faster-whisper
```

Nota: La primera vez que se ejecute el script, `faster-whisper` descargara automaticamente los pesos del modelo `large-v3-turbo`.

## Uso

1. Verifica que el archivo de audio que deseas transcribir se encuentre en el mismo directorio que `test.py` (o actualiza la variable `audio_path` en `test.py` con la ruta correspondiente).
2. Ejecuta el script:

```bash
python test.py
```

3. Al finalizar, revisa la salida en consola o abre el archivo `transcripcion.txt` para consultar la transcripcion completa con marcas de tiempo.

## Ejemplo de salida

Contenido actual de `transcripcion.txt`:

```text
[0.11s -> 7.61s]  El último proyecto de nuestra lista encaja a la perfección ya que tiene aplicaciones directamente desde la fábrica y el control de la fábrica.
```

## Personalizacion

- **Uso de GPU**: Si cuentas con una tarjeta grafica NVIDIA compatible con CUDA, puedes cambiar la inicializacion del modelo en `test.py` a `device="cuda"` y `compute_type="float16"` para acelerar significativamente la transcripcion.
- **Tamano del modelo**: Puedes sustituir `"large-v3-turbo"` por variantes mas ligeras como `"small"` o `"medium"` si necesitas menor consumo de memoria RAM.
# STT
