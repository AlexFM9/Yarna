<div align="center">

# YARNA

### Tutor Conversacional Inteligente de Doble Canal para Práctica Oral de Inglés

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio%204%2B-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)
![Local-First](https://img.shields.io/badge/Inference-Local--First-2EA44F?style=for-the-badge)
![SUS](https://img.shields.io/badge/SUS%20Score-82.9%2F100-10B981?style=for-the-badge)
![Latency](https://img.shields.io/badge/p95%20Actual-7.29s%20(Obj.%20%3C1.8s)-D97706?style=for-the-badge)

**Asignatura:** Interfaces Inteligentes  
**Equipo:** Alexander Fontán Moreira · Antonio Formoso Rey · Carlota Marra Rodríguez

[Memoria (`docs/Memoria_YARNA.docx`)](./docs/Memoria_YARNA.docx) · [Especificación (`AGENTS.md`)](./AGENTS.md) · [Mapa del Código (`MAPA_DEL_CODIGO.md`)](./MAPA_DEL_CODIGO.md) · [Resultados (`results/`)](./results/) · [Modelos (`models/`)](./models/README.md)

</div>

---

## Visión General

**YARNA** es un tutor conversacional inteligente para la práctica oral del inglés mediante una **interfaz de voz bidireccional y adaptativa de doble canal**.

Permite mantener diálogos guiados por voz en escenarios simulados (*roleplay*), separando la respuesta oral fluida con *recast* implícito de las tarjetas de corrección gramatical o pragmática en pantalla, y adaptándose al perfil `[Nivel MCER, Registro Social, Escenario]` elegido por el alumno.

---

## Características Principales

* **Estrategia de Doble Canal (HCI):**
  * **Canal Auditivo (Síncrono / Inmersivo):** Reproduce automáticamente la respuesta del tutor aplicando *recast* implícito para reformular errores sin cortar la conversación.
  * **Canal Visual (Asíncrono / Persistente):** Subraya las diferencias en la burbuja del usuario y muestra tarjetas en el panel derecho **solo cuando hay errores o avisos** (`grammar` en ámbar y `pragmatics` en violeta), ocultando las tarjetas `ok`.
* **Interfaz Web de Mensajería (`Gradio`):**
  * Grabación y envío automático con un único botón sin solapamiento de indicadores de carga al transcribir.
  * Reproducción automática mediante `<audio>` nativo, selector de tema claro/oscuro coherente desde el inicio y desplazamiento automático del chat.
  * Gestión de múltiples conversaciones organizadas por carpetas (filtrar, mover, sincronizar historial y **eliminar conversaciones**) más un aviso único de reenganche por silencio (`90 s` en `A2`, `75 s` en `B2/C1`).
* **Adaptabilidad por Perfil `[Nivel MCER, Registro Social, Escenario]`:**
  * **Nivel Básico (`A2`):** Síntesis pausada (`0.80x`, `piper_length_scale=1.25`), ventana VAD de `2.0 s`, reenganche a los `90 s` y alta tolerancia conversacional.
  * **Nivel Avanzado (`B2/C1`):** Síntesis a ritmo nativo (`1.05x`, `piper_length_scale=0.95`), ventana VAD de `0.9 s`, reenganche a los `75 s` y mayor exigencia léxica, gramatical y pragmática.
  * **Registros Pragmáticos:** *Formal / Laboral*, *Urbano / Informal* y *Familiar / Cotidiano*.
* **Pipeline Local-First:**
  * Audio normalizado a **PCM mono 16 kHz** (`float32` en `[-1.0, 1.0]`) mediante filtrado polifásico `resample_poly` desde 48 kHz.
  * `Silero VAD` vectorizado en modo bloque, `faster-whisper` (`CUDA FP16` automático / `CPU INT8`, `beam_size=1`, filtro de alucinaciones en silencios), `Ollama` (`llama3.2` con esquema JSON estricto en streaming) y `Piper TTS` en ONNX lanzado en paralelo (`stream_turn_handler`) al cerrarse la respuesta oral.
* **Máquina de Estados con *Input Lock*:** Ciclo (`IDLE` $\rightarrow$ `LISTENING` $\rightarrow$ `PROCESSING` $\rightarrow$ `SPEAKING`) que bloquea el micrófono durante la locución para evitar realimentación acústica.

---

## Arquitectura y Stack Tecnológico

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ CAPA 1: CLIENTE UI (Gradio Web Client)                                  │
│ • Grabación en 1 botón (48->16 kHz) y reproducción automática <audio>   │
│ • Carpetas, borrado de chats, tema claro/oscuro y vista dual asíncrona  │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ CAPA 2: CONTROL Y ORQUESTACIÓN (Python + Pydantic)                      │
│ • Máquina de Estados Finitos (IDLE, LISTENING, PROCESSING, SPEAKING)    │
│ • Streaming LLM (category -> reply -> correction -> explanation)        │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ CAPA 3: PIPELINE DE INFERENCIA IA                                       │
│ • [Silero VAD] ──► [faster-whisper STT] ──► [LLM] ──► [Piper TTS]       │
└─────────────────────────────────────────────────────────────────────────┘
```

| Componente | Tecnología | Rol en el sistema |
| :--- | :--- | :--- |
| **Interfaz Web** | `Gradio >= 4.0` | Doble canal asíncrono (`stream_turn_handler`), `<audio>` nativo y gestión multichat |
| **Detección de Voz** | `Silero VAD` | Umbral adaptativo y recorte rápido de silencios dependiente del nivel MCER |
| **Transcripción (STT)** | `faster-whisper` | Inferencia CTranslate2 (`CUDA FP16` / `CPU INT8`, `beam_size=1`) y filtro en silencios |
| **Orquestación LLM** | `Ollama` / `OpenAI` / `Gemini` + `Pydantic` | Contrato JSON estricto (`category` primero), *streaming* `on_oral_ready` y degradación elegante |
| **Síntesis Vocal (TTS)** | `Piper TTS` (ONNX) | Voz VITS local (`en_US-lessac-medium.onnx`) con modulación por `length_scale` |
| **Evaluación y Tests** | `pytest`, `jiwer`, `perf_counter` | 46 tests automatizados, benchmark WER (L2-ARCTIC), latencia `p95`/`RTF` y cuestionario SUS |

---

## Estructura del Repositorio

```text
yarna/
├── AGENTS.md                  # Especificación técnica maestra y guía de arquitectura
├── MAPA_DEL_CODIGO.md         # Mapa técnico de módulos, clasificación LLM y métricas
├── README.md                  # Documentación general del proyecto y resultados
├── requirements.txt           # Dependencias Python
├── .env.example               # Plantilla de variables de entorno y rutas de modelos
├── docs/
│   ├── Memoria_YARNA.docx     # Memoria final del proyecto
│   └── historico/             # Documentación archivada de planificación interna
├── results/
│   ├── wer_tabla.txt          # Tabla resumen de WER/CER/latencia STT en CPU
│   ├── wer.json               # Resultados detallados de evaluación acústica
│   ├── latency_20261205.txt   # Perfilado secuencial de latencia por etapa (20 turnos)
│   └── sus_resultados.txt     # Resultados del cuestionario de usabilidad SUS
├── data/
│   └── l2_arctic/             # Subconjunto de audio y transcripciones L2-ARCTIC (WER)
├── models/                    # Pesos locales Piper ONNX (incluido) y caché Whisper
│   ├── en_US-lessac-medium.onnx
│   ├── en_US-lessac-medium.onnx.json
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── config.py              # Constantes acústicas, parámetros MCER y configuración
│   ├── audio/
│   │   ├── vad.py             # Normalización PCM 16 kHz, resample_poly y Silero VAD
│   │   ├── stt.py             # Wrapper de faster-whisper y filtro de alucinaciones
│   │   └── tts.py             # Wrapper de Piper TTS con modulación de velocidad
│   ├── core/
│   │   ├── schemas.py         # Contratos Pydantic (TutorResponse, SessionProfile)
│   │   ├── prompts.py         # System Prompts por Nivel/Registro y reglas L2
│   │   ├── orchestrator.py    # Historial deslizante, streaming Ollama y fallbacks
│   │   └── state_machine.py   # Máquina de estados finitos e Input Lock
│   └── ui/
│       └── app.py             # Interfaz web Gradio de doble canal y gestión de chats
└── tests/
    ├── test_audio_pipeline.py # Tests unitarios de VAD, resample_poly, STT y TTS
    ├── test_core.py           # Tests de esquemas, prompts, FSM y orquestador
    ├── test_ui_integration.py # Tests de integración UI, streaming, borrado y silencio
    ├── eval_wer.py            # Benchmark offline de WER/CER/RTF sobre L2-ARCTIC
    └── eval_latency.py        # Perfilado de latencia por etapa (RTF y p95)
```

---

## Instalación y Puesta en Marcha

### 1. Crear entorno e instalar dependencias

```bash
python -m venv .venv
```

```powershell
# En Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

```bash
# En Linux / macOS
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

### 2. Configurar Ollama y variables de entorno

```bash
cp .env.example .env
```

1. Inicia el servidor local de **Ollama** y descarga el modelo por defecto:

```bash
ollama serve
ollama pull llama3.2
```

2. La voz local de **Piper TTS** (`models/en_US-lessac-medium.onnx` y `.json`) ya viene incluida en [`models/`](./models/README.md). En `.env` puedes ajustar proveedor LLM (`ollama`, `openai`, `gemini`) o dispositivo STT (`WHISPER_DEVICE=auto|cuda|cpu`).

### 3. Ejecutar la aplicación

```bash
python -m src.ui.app
```

La interfaz web quedará disponible en `http://127.0.0.1:7860`.

---

## Pruebas y Resultados Experimentales

Los registros completos de evaluación se encuentran en [`results/`](./results/) y se detallan en [`docs/Memoria_YARNA.docx`](./docs/Memoria_YARNA.docx):

```bash
# Suite automatizada completa (46 tests unitarios y de integración)
python -m pytest -v

# Perfilado secuencial de latencia (2 turnos de calentamiento + 20 medidos)
python -m tests.eval_latency

# Benchmark de WER/CER/RTF sobre L2-ARCTIC
python -m tests.eval_wer --dataset-dir data/l2_arctic --models tiny base small
```

### 1. Reconocimiento de voz (WER en L2-ARCTIC — [`results/wer_tabla.txt`](./results/wer_tabla.txt))

Evaluación sobre 40 locuciones no nativas de `data/l2_arctic` ejecutada en **CPU**:

| Modelo | Device | Muestras | WER (%) | CER (%) | Latencia Media (ms) | p95 (ms) | RTF |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny.en` | `cpu` | 40 | 24.48 % | 13.34 % | 397.6 | 395.0 | 0.099 |
| `base.en` | `cpu` | 40 | 21.09 % | 11.79 % | 685.4 | 717.1 | 0.170 |
| `small.en` | `cpu` | 40 | 15.10 % | 8.38 % | 2097.7 | 2280.2 | 0.522 |

`base.en` ofrece el mejor compromiso entre tasa de error (`21.09 %`) y presupuesto temporal en CPU; `small.en` reduce el error al `15.10 %`, pero su `p95` en CPU (`2.28 s`) supera por sí solo el presupuesto de turno.

### 2. Latencia de extremo a extremo ([`results/latency_20261205.txt`](./results/latency_20261205.txt))

Comparativa del perfilado secuencial en **CPU** (20 turnos tras calentamiento con `base.en`, `llama3.2` en Ollama y `Piper` real):

| Etapa | Inicial (s) | Optimizada (s) |
| :--- | :---: | :---: |
| **VAD** | `0.042` | `0.014` |
| **STT** | `1.176` | `0.614` |
| **LLM** | `10.278` | `4.852` |
| **TTS** | `0.003` *(respaldo simulado)* | `0.149` *(Piper real)* |
| **Total medio** | `11.499` | `5.629` (**-51 %**) |
| **Latencia `p95`** | `13.360` | `7.290` (**-45 %**) |
| **Factor tiempo real (`RTF`)** | `4.60` | `3.65` |

> **Estado respecto al objetivo (`p95 < 1.8 s`):** En el perfilado secuencial de referencia **no se alcanza el objetivo** (`p95 = 7.29 s`), ya que el LLM concentra alrededor del **86 %** del tiempo total (`4.85 s`). Como mitigación arquitectónica, la interfaz web ejecuta `stream_turn_handler` para adelantar la reproducción TTS en cuanto el stream cierra la respuesta oral (y permite aceleración CUDA automática si el equipo dispone de GPU compatible).

### 3. Usabilidad (`SUS` — [`results/sus_resultados.txt`](./results/sus_resultados.txt))

Evaluación de usabilidad con **6 usuarios** mediante el cuestionario estandarizado *System Usability Scale*:
* **Puntuación media:** **`82.9 / 100`** (por encima del umbral de referencia de `68`; puntuaciones individuales: `[90.0, 82.5, 85.0, 75.0, 87.5, 77.5]`).
* **Valoración:** Los usuarios destacan la naturalidad de la corrección por voz sin interrupciones, la utilidad de las tarjetas visuales y la velocidad lenta en `A2`; el único punto de mejora señalado coincide con los `4–5 s` de espera en la respuesta cuando corre en local sin GPU.
