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
  - `LEVEL_INSTRUCTIONS` ([L8-L18](./src/core/prompts.py#L8-L18)), `REGISTER_INSTRUCTIONS` ([L20-L35](./src/core/prompts.py#L20-L35)) y `_PRAGMATICS_EXAMPLES` ([L37-L56](./src/core/prompts.py#L37-L56)): exigen detectar errores gramaticales, preposiciones, calcos L2, estructuras rotas y muletillas informales en registro formal.
  - `build_system_prompt()` ([L58-L105](./src/core/prompts.py#L58-L105)): define la secuencia compacta `category -> reply -> correction -> explanation`, el *recast* implícito y los ejemplos *few-shot*.
  - `get_reengagement_prompt()` ([L108-L112](./src/core/prompts.py#L108-L112)): mensaje de reenganche tras expirar `silence_timeout_sec`.

- **Llamada al LLM, memoria deslizante, streaming y validación — [`src/core/orchestrator.py`](./src/core/orchestrator.py)**
  - `_OllamaCompactOutput` / `_OLLAMA_RESPONSE_SCHEMA` ([L31-L40](./src/core/orchestrator.py#L31-L40)): esquema JSON plano GBNF para Ollama que clasifica primero `category` y exige las 4 claves (`category`, `reply`, `correction`, `explanation`).
  - `_extract_complete_json_string_field()` ([L43-L65](./src/core/orchestrator.py#L43-L65)): extrae `"reply"` en cuanto se cierra durante el *streaming* para disparar el TTS en paralelo sin esperar a `correction`/`explanation`.
  - `CognitiveOrchestrator` ([L68](./src/core/orchestrator.py#L68)):
    - `process_turn()` ([L83-L115](./src/core/orchestrator.py#L83-L115)): punto de entrada del turno, reintento único ante error y actualización de la ventana deslizante `self._history` (`deque`).
    - `_call_llm()` ([L190-L289](./src/core/orchestrator.py#L190-L289)): invocación real a **Ollama** (`stream=True`, `num_ctx=1024`, `num_predict=140`, `temperature=0.15`, `repeat_penalty=1.15`), **OpenAI**, **Gemini** o `mock`.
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
  - `VoiceActivityDetector` ([L212-L530](./src/audio/vad.py#L212-L530)): Silero VAD en ventanas de 512 muestras (32 ms) + umbral adaptativo ($E_{\text{base}} + \alpha \cdot \sigma$ en `_adaptive_energy_threshold`, [L296](./src/audio/vad.py#L296)), modo *streaming* (`process_chunk`, [L353](./src/audio/vad.py#L353)) y modo bloque optimizado con RMS vectorizado en NumPy + evaluación Silero en extremos (`extract_speech_segment`, [L436](./src/audio/vad.py#L436)).

- **Reconocimiento de voz (STT) — [`src/audio/stt.py`](./src/audio/stt.py)**
  - `_SILENCE_HALLUCINATIONS` ([L43-L52](./src/audio/stt.py#L43-L52)): filtro de cierres alucinados de Whisper (`"thanks for watching"`, etc.).
  - `_register_nvidia_dll_dirs()` ([L56-L82](./src/audio/stt.py#L56-L82)): registra librerías CUDA (`cuda_v12` de Ollama / ruedas `nvidia-*`) en Windows.
  - `FasterWhisperSTT` ([L131-L418](./src/audio/stt.py#L131-L418)): wrapper CTranslate2 (`base.en` en `cuda/float16` con fallback automático a `cpu/int8`), `transcribe()` ([L280](./src/audio/stt.py#L280)) devolviendo `text`, `inicio_ms`, `fin_ms` y `confidence`, y `_decode_with_cuda_fallback()` ([L385](./src/audio/stt.py#L385)) con `beam_size=1` y `temperature=0.0`.

- **Síntesis de voz (TTS) — [`src/audio/tts.py`](./src/audio/tts.py)**
  - `PiperTTSEngine` ([L59-L283](./src/audio/tts.py#L59-L283)): inferencia VITS en ONNX local (`models/en_US-lessac-medium.onnx`), modulación de velocidad prosódica (`compute_length_scale`: `1 / rate`), re-muestreo `22050 Hz -> 16000 Hz` (`_resample_to_target`) y `synthesize()`.

---

## 5. Interfaz Web de Doble Canal (Capa 1)

- **[`src/ui/app.py`](./src/ui/app.py)**
  - **Estilos y JS en navegador:** `CUSTOM_CSS` ([L40](./src/ui/app.py#L40)), reglas `.no-flicker-html` y animación `.status-processing`, `INIT_THEME_JS` ([L396](./src/ui/app.py#L396), fuerza modo claro inicial) y `AUTOPLAY_TTS_JS` ([L428](./src/ui/app.py#L428), reproducción automática inmediata de la voz del tutor).
  - **Renderizado visual y subrayado de diferencias:**
    - `_highlight_user_mistakes()` ([L580](./src/ui/app.py#L580)): usa `difflib.SequenceMatcher` para subrayar palabra a palabra lo que difiere entre la transcripción del usuario y `card.correction`.
    - `_render_chat_window()` ([L617](./src/ui/app.py#L617)) y `_render_error_cards()` ([L674](./src/ui/app.py#L674), filtra y muestra únicamente tarjetas `grammar` y `pragmatics`).
  - **Gestión multichat y doble canal asíncrono:**
    - `warmup_shared_pipeline()` ([L843](./src/ui/app.py#L843)): precarga modelos en orden `orchestrator -> vad -> stt -> tts`.
    - `delete_active_chat_handler()` ([L1245](./src/ui/app.py#L1245)): elimina la conversación activa, cambia al siguiente chat disponible (sincronizando historial) o regresa a la vista inicial si era el último.
    - `stream_turn_handler()` ([L1527](./src/ui/app.py#L1527)): generador en un solo evento Gradio (`show_progress="hidden"`) que emite `PROCESANDO...`, lanza **TTS temprano** en `SPEAKING` en cuanto cierra `"reply"` y actualiza asíncronamente subrayados y tarjetas en el panel derecho sin cortar el audio en curso.
    - `on_audio_playback_end()` ([L1877](./src/ui/app.py#L1877)), `check_silence_timeout()` ([L1888](./src/ui/app.py#L1888)) y `_sync_silence_timer()` ([L1826](./src/ui/app.py#L1826), timer *one-shot*).
  - **Construcción y arranque:** `build_app()` ([L1941](./src/ui/app.py#L1941)) y `main()` ([L2369](./src/ui/app.py#L2369)).

---

## 6. Documentación, resultados experimentales, evaluación y tests

- **Documentación y artefactos del repositorio:**
  - [`docs/Memoria_YARNA.docx`](./docs/Memoria_YARNA.docx): memoria técnica final del proyecto.
  - [`docs/historico/`](./docs/historico/): archivo histórico de planificación interna.
  - [`data/l2_arctic/`](./data/l2_arctic/): muestras de audio y anotaciones usadas en el benchmark de WER.
  - [`results/`](./results/): salidas registradas de las evaluaciones (`wer_tabla.txt`, `wer.json`, `latency_20261205.txt`, `sus_resultados.txt`).

- **Evaluación acústica (`WER`, `CER`, `RTF` y latencia STT sobre L2-ARCTIC) — [`tests/eval_wer.py`](./tests/eval_wer.py)**
  - `normalize_transcript()`, `compute_wer_score()`, `discover_l2_arctic_samples()`, `evaluate_wer()`, `compare_models()` y `format_markdown_table()`.

- **Perfilado de latencia end-to-end (`T_VAD + T_STT + T_LLM + T_TTS`, `RTF` y `p95 < 1.8 s`) — [`tests/eval_latency.py`](./tests/eval_latency.py)**
  - `_load_pipeline_stages()`, `_build_real_or_synthetic_utterance()` y `run_latency_profile()`.

- **Suite de tests automatizados (`pytest`, 46 tests)**
  - [`tests/test_audio_pipeline.py`](./tests/test_audio_pipeline.py): normalización PCM, buffer circular, VAD por nivel, STT (`cuda`/`cpu`, `beam_size=1`, alucinaciones), Piper TTS y `eval_wer`.
  - [`tests/test_core.py`](./tests/test_core.py): contratos Pydantic, máquina de estados, prompts, degradación elegante, esquema `category -> reply -> correction -> explanation` y streaming.
  - [`tests/test_ui_integration.py`](./tests/test_ui_integration.py): integración UI + FSM + audio, doble canal asíncrono `stream_turn_handler`, borrado de conversaciones, timer *one-shot*, tarjetas solo de avisos/errores, modo claro inicial y autoplay TTS.

---

## 7. Flujo completo de un turno de voz

```text
mic_input.stop_recording / upload / send_btn.click [app.py:build_app]
  └─► stream_turn_handler (1 evento Gradio, show_progress="hidden") [app.py:1527]
        ├─► Yield 1 inmediato: status "PROCESANDO..." (sin re-subir el audio)
        ├─► _ensure_audio_16k_mono [app.py:736]
        ├─► VoiceActivityDetector.extract_speech_segment [vad.py:436]
        ├─► FasterWhisperSTT.transcribe (beam_size=1) [stt.py:280]
        ├─► CognitiveOrchestrator.process_turn (streaming JSON) [orchestrator.py:83]
        │     ├─► 1.º clasifica category: grammar | pragmatics | ok
        │     ├─► 2.º cierra reply ─► on_oral_ready ─► PiperTTSEngine.synthesize [tts.py:264]
        │     └─► Yield 2 (Canal Auditivo): emite audio <audio autoplay> en SPEAKING
        └─► 3.º cierra correction/explanation ─► Yield 3 (Canal Visual): subrayados + tarjeta
```
