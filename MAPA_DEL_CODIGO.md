# Mapa Técnico del Código — YARNA

Documento de referencia rápida con la ubicación exacta de cada módulo, lógica del LLM, clasificación de errores, pipeline acústico, interfaz Gradio y métricas de evaluación experimental.

---

## 1. Configuración global y perfiles adaptativos

- **[`src/config.py`](./src/config.py)**
  - `SAMPLE_RATE = 16000` y `LATENCY_P95_TARGET_SEC = 1.8` ([L16-L18](./src/config.py#L16-L18)).
  - `LEVEL_PARAMS` ([L20-L33](./src/config.py#L20-L33)): hiperparámetros por nivel MCER (`A2` y `B2/C1`): velocidad de habla (`speech_rate`), `piper_length_scale`, ventana de silencio del VAD (`vad_silence_sec`) y umbral de reenganche (`silence_timeout_sec`: `90.0 s` en A2, `75.0 s` en B2/C1).
  - `Settings` ([L43-L58](./src/config.py#L43-L58)): carga variables de `.env` (`LLM_PROVIDER`, `OLLAMA_MODEL`, `WHISPER_MODEL_SIZE`, `WHISPER_DEVICE`, `PIPER_MODEL_PATH`, `MAX_HISTORY_TURNS`).
- **[`.env.example`](./.env.example)** (y `.env` local no versionado): selección de proveedor LLM (`ollama | openai | gemini | mock`) y rutas a pesos locales en `models/`.

---

## 2. Dónde está el LLM y dónde se hace la clasificación (`grammar` / `pragmatics` / `ok`)

El sistema **no utiliza un clasificador ML independiente**: la evaluación sintáctica/pragmática, la clasificación en 3 categorías y el *recast* implícito se resuelven en una sola pasada del LLM mediante **Structured Outputs (esquema JSON estricto)** y post-validación en Python:

- **Contratos de datos y etiquetas de clasificación — [`src/core/schemas.py`](./src/core/schemas.py)**
  - `CEFRLevel` (`A2`, `B2/C1`) ([L10-L14](./src/core/schemas.py#L10-L14)) y `SocialRegister` (`formal`, `informal`, `everyday`) ([L17-L22](./src/core/schemas.py#L17-L22)).
  - `CorrectionCategory` ([L25-L30](./src/core/schemas.py#L25-L30)): enum con las 3 clases de salida (`grammar`, `pragmatics`, `ok`).
  - `SessionProfile` ([L33-L38](./src/core/schemas.py#L33-L38)), `VisualCard` ([L41-L46](./src/core/schemas.py#L41-L46)), `ProsodyFlags` ([L49-L53](./src/core/schemas.py#L49-L53)) y `TutorResponse` ([L56-L62](./src/core/schemas.py#L56-L62)).

- **Reglas pedagógicas y criterios de clasificación (Prompts) — [`src/core/prompts.py`](./src/core/prompts.py)**
  - `LEVEL_INSTRUCTIONS` ([L8-L17](./src/core/prompts.py#L8-L17)), `REGISTER_INSTRUCTIONS` ([L19-L32](./src/core/prompts.py#L19-L32)) y `_PRAGMATICS_EXAMPLES` ([L34-L53](./src/core/prompts.py#L34-L53)).
  - `build_system_prompt()` ([L56-L97](./src/core/prompts.py#L56-L97)): define las reglas de clasificación (`grammar` para errores verbales/sintácticos/calcos, `pragmatics` para registro/cortesía, `ok` solo si la frase es natural y correcta), el *recast* implícito y los ejemplos *few-shot*.
  - `get_reengagement_prompt()` ([L100-L104](./src/core/prompts.py#L100-L104)): mensaje de reenganche tras expirar `silence_timeout_sec`.

- **Llamada al LLM, memoria deslizante, streaming y validación — [`src/core/orchestrator.py`](./src/core/orchestrator.py)**
  - `_OllamaCompactOutput` / `_OLLAMA_RESPONSE_SCHEMA` ([L31-L40](./src/core/orchestrator.py#L31-L40)): esquema JSON plano GBNF para Ollama (`reply`, `category`, `correction`, `explanation`).
  - `_extract_complete_json_string_field()` ([L43-L65](./src/core/orchestrator.py#L43-L65)): extrae `"reply"` en cuanto se cierra durante el *streaming* para disparar el TTS en paralelo.
  - `CognitiveOrchestrator` ([L68](./src/core/orchestrator.py#L68)):
    - `process_turn()` ([L83-L115](./src/core/orchestrator.py#L83-L115)): punto de entrada del turno, reintento único ante error y actualización de la ventana deslizante `self._history` (`deque`).
    - `_call_llm()` ([L190-L289](./src/core/orchestrator.py#L190-L289)): invocación real a **Ollama** (`stream=True`, `num_ctx=1024`, `num_predict=180`, `repeat_penalty=1.15`), **OpenAI**, **Gemini** o `mock`.
    - `_parse_with_degradation()` ([L318-L370](./src/core/orchestrator.py#L318-L370)): valida `VisualCard` y `ProsodyFlags` con degradación elegante (prioriza siempre `oral_response`) y limpia falsos positivos (si `category == ok`, si `correction` y `explanation` vienen vacíos o si `correction` coincide con `transcript`).
    - `_build_contingency_response()` ([L372-L381](./src/core/orchestrator.py#L372-L381)): respuesta acústica de contingencia si fallan ambos intentos.

---

## 3. Máquina de Estados e *Input Lock*

- **[`src/core/state_machine.py`](./src/core/state_machine.py)**
  - `SystemState` ([L8-L14](./src/core/state_machine.py#L8-L14)): estados `IDLE`, `LISTENING`, `PROCESSING`, `SPEAKING`.
  - `StateMachine` ([L17-L61](./src/core/state_machine.py#L17-L61)): controla las transiciones estrictas (`start_session`, `on_speech_ended`, `on_response_ready`, `on_playback_finished`, `stop_session`) y la propiedad `is_input_locked` (`True` en `PROCESSING` y `SPEAKING`).

---

## 4. Pipeline Acústico (Capa 3: VAD -> STT -> TTS)

- **Detección de voz y normalización PCM — [`src/audio/vad.py`](./src/audio/vad.py)**
  - `normalize_pcm()` ([L99-L133](./src/audio/vad.py#L99-L133)): convierte a mono `float32` en `[-1.0, 1.0]`, elimina *DC offset* y normaliza pico sin amplificar silencio.
  - `CircularPCMBuffer` ([L136-L209](./src/audio/vad.py#L136-L209)): buffer de *pre-roll* (0.5 s) para no recortar fonemas iniciales.
  - `VoiceActivityDetector` ([L212-L492](./src/audio/vad.py#L212-L492)): Silero VAD en ventanas de 512 muestras (32 ms) + umbral adaptativo ($E_{\text{base}} + \alpha \cdot \sigma$ en `_adaptive_energy_threshold`, [L296](./src/audio/vad.py#L296)), modo *streaming* (`process_chunk`, [L353](./src/audio/vad.py#L353)) y modo bloque (`extract_speech_segment`, [L436](./src/audio/vad.py#L436)).

- **Reconocimiento de voz (STT) — [`src/audio/stt.py`](./src/audio/stt.py)**
  - `_SILENCE_HALLUCINATIONS` ([L43-L53](./src/audio/stt.py#L43-L53)): filtro de cierres alucinados de Whisper (`"thanks for watching"`, etc.).
  - `_register_nvidia_dll_dirs()` ([L56-L82](./src/audio/stt.py#L56-L82)): registra librerías CUDA (`cuda_v12` de Ollama / ruedas `nvidia-*`) en Windows.
  - `FasterWhisperSTT` ([L131-L404](./src/audio/stt.py#L131-L404)): wrapper CTranslate2 (`base.en` en `cuda/float16` con fallback automático a `cpu/int8`), `transcribe()` ([L280](./src/audio/stt.py#L280)) devolviendo `text`, `inicio_ms`, `fin_ms` y `confidence`, y `_decode_with_cuda_fallback()` ([L385](./src/audio/stt.py#L385)) con `beam_size=2` y `temperature=0.0`.

- **Síntesis de voz (TTS) — [`src/audio/tts.py`](./src/audio/tts.py)**
  - `PiperTTSEngine` ([L59-L283](./src/audio/tts.py#L59-L283)): inferencia VITS en ONNX local (`models/en_US-lessac-medium.onnx`), modulación de velocidad prosódica (`compute_length_scale`: `1 / rate`), re-muestreo `22050 Hz -> 16000 Hz` (`_resample_to_target`) y `synthesize()`.

---

## 5. Interfaz Web de Doble Canal (Capa 1)

- **[`src/ui/app.py`](./src/ui/app.py)**
  - **Estilos y JS en navegador:** `CUSTOM_CSS` ([L40](./src/ui/app.py#L40)), `INIT_THEME_JS` ([L384](./src/ui/app.py#L384), fuerza modo claro inicial) y `AUTOPLAY_TTS_JS` ([L416](./src/ui/app.py#L416), reproducción automática inmediata de la voz del tutor).
  - **Renderizado visual y subrayado de diferencias:**
    - `_highlight_user_mistakes()` ([L568](./src/ui/app.py#L568)): usa `difflib.SequenceMatcher` para subrayar palabra a palabra lo que difiere entre la transcripción del usuario y `card.correction`.
    - `_render_chat_window()` ([L605](./src/ui/app.py#L605)) y `_render_error_cards()` ([L662](./src/ui/app.py#L662), filtra y muestra únicamente tarjetas `grammar` y `pragmatics`).
  - **Conexión con Capa 2 y 3:**
    - `warmup_shared_pipeline()` ([L831](./src/ui/app.py#L831)): precarga modelos en orden `orchestrator -> vad -> stt -> tts` para reservar VRAM GPU.
    - `_run_pipeline_turn()` ([L974](./src/ui/app.py#L974)): ejecuta `[VAD -> STT -> Orchestrator en streaming + Piper TTS en paralelo mediante _start_tts_early]` ([L1034](./src/ui/app.py#L1034)).
    - `process_turn_handler()` ([L1260](./src/ui/app.py#L1260)), `on_audio_playback_end()` ([L1414](./src/ui/app.py#L1414)), `check_silence_timeout()` ([L1425](./src/ui/app.py#L1425)) y `_sync_silence_timer()` ([L1363](./src/ui/app.py#L1363), timer *one-shot*).
  - **Construcción y arranque:** `build_app()` ([L1478](./src/ui/app.py#L1478)) y `main()` ([L1875](./src/ui/app.py#L1875)).

---

## 6. Métricas de evaluación del algoritmo y tests

- **Evaluación acústica (`WER`, `CER`, `RTF` y latencia STT sobre L2-ARCTIC) — [`tests/eval_wer.py`](./tests/eval_wer.py)**
  - `normalize_transcript()` ([L79](./tests/eval_wer.py#L79)): expansión de contracciones inglesas y limpieza de puntuación (`jiwer`).
  - `compute_wer_score()` ([L137](./tests/eval_wer.py#L137)): calcula **WER** y **CER** con `jiwer` (con respaldo de distancia de Levenshtein en `_levenshtein_distance`, [L115](./tests/eval_wer.py#L115)).
  - `discover_l2_arctic_samples()` ([L214](./tests/eval_wer.py#L214)), `evaluate_wer()` ([L277](./tests/eval_wer.py#L277)), `compare_models()` ([L344](./tests/eval_wer.py#L344)) y `format_markdown_table()` ([L365](./tests/eval_wer.py#L365)) para generar tablas comparativas (`tiny`, `base`, `small`).

- **Perfilado de latencia end-to-end (`T_VAD + T_STT + T_LLM + T_TTS`, `RTF` y `p95 < 1.8 s`) — [`tests/eval_latency.py`](./tests/eval_latency.py)**
  - `_load_pipeline_stages()` ([L53](./tests/eval_latency.py#L53)): instancia las 4 etapas reales y registra en `FALLBACK_REASONS` si alguna cae en respaldo simulado.
  - `_build_real_or_synthetic_utterance()` ([L177](./tests/eval_latency.py#L177)): genera audio hablado real con Piper si existe el modelo ONNX.
  - `run_latency_profile()` ([L193](./tests/eval_latency.py#L193)): ejecuta turnos de *warmup* y mide media por etapa, media total, percentil `p95_latency_sec`, `rtf` y `meets_target` (`p95 < 1.8`).

- **Suite de tests automatizados (`pytest`)**
  - [`tests/test_audio_pipeline.py`](./tests/test_audio_pipeline.py): normalización PCM, buffer circular, VAD por nivel, STT (`cuda`/`cpu`, alucinaciones), Piper TTS (`length_scale`, re-muestreo) y `eval_wer`.
  - [`tests/test_core.py`](./tests/test_core.py): contratos Pydantic, máquina de estados, prompts, degradación elegante, limpieza de falsos positivos y streaming del orquestador.
  - [`tests/test_ui_integration.py`](./tests/test_ui_integration.py): integración extremo a extremo UI + FSM + audio, anti-spam del timer, historial multichat, tarjetas solo de avisos/errores, modo claro inicial y autoplay TTS.

---

## 7. Flujo completo de un turno de voz

```text
mic_input.stop_recording [app.py:1800]
  └─► process_turn_handler [app.py:1260]
        ├─► _ensure_audio_16k_mono [app.py:724]
        ├─► VoiceActivityDetector.extract_speech_segment [vad.py:436]
        ├─► FasterWhisperSTT.transcribe [stt.py:280]
        ├─► CognitiveOrchestrator.process_turn [orchestrator.py:83]
        │     ├─► build_system_prompt [prompts.py:56]
        │     └─► clasificación JSON: grammar | pragmatics | ok
        ├─► PiperTTSEngine.synthesize (en paralelo vía _start_tts_early) [tts.py:264]
        └─► Reproducción automática (AUTOPLAY_TTS_JS) + tarjeta visual si hay error/aviso
```
