"""Perfilado de latencia por etapa (RTF y p95 < 1.8s)."""

from __future__ import annotations

import os
import time
from typing import Callable

import numpy as np

from src.config import LATENCY_P95_TARGET_SEC, SAMPLE_RATE, Settings
from src.core.schemas import (
    CEFRLevel,
    ProsodyFlags,
    SessionProfile,
    SocialRegister,
    TutorResponse,
    VisualCard,
)


DEFAULT_UTTERANCE_TEXT = "I would like a coffee please."

# Etapas que han caído en respaldo simulado (su latencia NO es real): {etapa: motivo}.
FALLBACK_REASONS: dict[str, str] = {}


def _is_contingency(resp: TutorResponse) -> bool:
    try:
        from src.core.orchestrator import CONTINGENCY_ORAL_RESPONSE

        return resp.oral_response == CONTINGENCY_ORAL_RESPONSE
    except ImportError:
        return False


def _mark_fallback(stage: str, reason: object) -> None:
    FALLBACK_REASONS.setdefault(stage, f"{type(reason).__name__}: {reason}")


def _build_synthetic_utterance(duration_sec: float = 2.5) -> np.ndarray:
    """Genera una señal PCM 16 kHz float32 sintética para benchmark."""
    num_samples = int(SAMPLE_RATE * duration_sec)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False, dtype=np.float32)
    signal = (
        0.2
        * np.sin(2.0 * np.pi * 220.0 * t)
        * (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t))
    )
    return signal.astype(np.float32)


def _load_pipeline_stages() -> tuple[
    Callable[[np.ndarray], object],
    Callable[[np.ndarray], str],
    Callable[[str, SessionProfile], TutorResponse],
    Callable[[str, float], np.ndarray],
]:
    """Carga etapas reales de Capa 2 y 3 con fallback si sus métodos aún no están listos."""
    settings = Settings()

    # 1. VAD
    vad_obj = None
    try:
        from src.audio.vad import VoiceActivityDetector

        try:
            vad_obj = VoiceActivityDetector(sample_rate=SAMPLE_RATE)
        except TypeError:
            vad_obj = VoiceActivityDetector()
    except Exception as exc:
        _mark_fallback("VAD", exc)
        vad_obj = None

    def vad_fn(audio: np.ndarray) -> object:
        if vad_obj is not None:
            try:
                if hasattr(vad_obj, "extract_speech_segment"):
                    return vad_obj.extract_speech_segment(audio, level="A2")
                return vad_obj.process_chunk(audio, level="A2")
            except (NotImplementedError, TypeError) as exc:
                _mark_fallback("VAD", exc)
        return float(np.mean(np.abs(audio)))

    # 2. STT
    stt_obj = None
    try:
        from src.audio.stt import FasterWhisperSTT

        try:
            stt_obj = FasterWhisperSTT(
                model_size=settings.whisper_model_size,
                device=os.getenv("WHISPER_DEVICE") or "auto",
            )
        except TypeError:
            stt_obj = FasterWhisperSTT()
    except Exception as exc:
        _mark_fallback("STT", exc)
        stt_obj = None

    def stt_fn(audio: np.ndarray) -> str:
        if stt_obj is not None:
            try:
                res = stt_obj.transcribe(audio)
                text = res["text"] if isinstance(res, dict) else str(res)
                # El tono sintético no contiene voz: sin texto el orquestador omite el LLM
                # y la latencia LLM saldría ~0. Se usa una frase fija para medir el LLM real.
                return text if text.strip() else DEFAULT_UTTERANCE_TEXT
            except (NotImplementedError, TypeError, ImportError, RuntimeError) as exc:
                _mark_fallback("STT", exc)
        return DEFAULT_UTTERANCE_TEXT

    # 3. Orchestrator (LLM)
    orch_obj = None
    try:
        from src.core.orchestrator import CognitiveOrchestrator

        try:
            orch_obj = CognitiveOrchestrator(settings=settings)
        except TypeError:
            orch_obj = CognitiveOrchestrator()
    except Exception as exc:
        _mark_fallback("LLM", exc)
        orch_obj = None

    def llm_fn(text: str, profile: SessionProfile) -> TutorResponse:
        if orch_obj is not None:
            try:
                resp = orch_obj.process_turn(text, profile)
                if _is_contingency(resp):
                    _mark_fallback(
                        "LLM",
                        "el orquestador devolvió la respuesta de contingencia "
                        "(¿Ollama no responde / modelo no cargado?)",
                    )
                return resp
            except (NotImplementedError, TypeError) as exc:
                _mark_fallback("LLM", exc)
        else:
            _mark_fallback("LLM", "orquestador no disponible")
        return TutorResponse(
            transcript=text,
            oral_response="Sure, coming right up! Would you like milk with that?",
            visual_card=VisualCard(),
            prosody_flags=ProsodyFlags(rate=0.80, pitch=0.0),
        )

    # 4. TTS
    tts_obj = None
    try:
        from src.audio.tts import PiperTTSEngine

        try:
            tts_obj = PiperTTSEngine(settings=settings)
        except TypeError:
            tts_obj = PiperTTSEngine()
    except Exception as exc:
        _mark_fallback("TTS", exc)
        tts_obj = None

    def tts_fn(text: str, rate: float) -> np.ndarray:
        if tts_obj is not None:
            try:
                res = tts_obj.synthesize(text, rate)
                if isinstance(res, tuple) and len(res) == 2:
                    return res[1]
                return res
            except (NotImplementedError, TypeError) as exc:
                _mark_fallback("TTS", exc)
        else:
            _mark_fallback("TTS", "motor TTS no disponible")
        return np.zeros(int(SAMPLE_RATE * 1.2), dtype=np.float32)

    return vad_fn, stt_fn, llm_fn, tts_fn


def _build_real_or_synthetic_utterance(
    tts_fn: Callable[[str, float], np.ndarray], duration_sec: float
) -> tuple[np.ndarray, float]:
    """Usa audio hablado generado por Piper si existe modelo ONNX; si no, onda sintética."""
    try:
        from pathlib import Path

        if Path(Settings().piper_model_path).exists():
            spoken = np.asarray(tts_fn(DEFAULT_UTTERANCE_TEXT, 1.0), dtype=np.float32)
            if spoken.size > 0 and float(np.max(np.abs(spoken))) > 1e-3:
                return spoken, spoken.size / SAMPLE_RATE
    except Exception:
        pass
    return _build_synthetic_utterance(duration_sec=duration_sec), duration_sec


def run_latency_profile(
    num_turns: int = 20,
    audio_duration_sec: float = 2.5,
    warmup_turns: int = 2,
) -> dict[str, float]:
    """Mide T_VAD + T_STT + T_LLM + T_TTS, RTF y p95 (< 1.8 s) en caliente.

    Antes de medir se ejecutan `warmup_turns` turnos completos descartados (carga de modelos,
    compilación de la gramática JSON, primera síntesis). Después se miden `num_turns` turnos.
    """
    FALLBACK_REASONS.clear()
    vad_fn, stt_fn, llm_fn, tts_fn = _load_pipeline_stages()
    profile = SessionProfile(
        level=CEFRLevel.A2,
        register_mode=SocialRegister.EVERYDAY,
        scenario="Pedir en una cafetería",
    )
    sample_audio, effective_duration_sec = _build_real_or_synthetic_utterance(
        tts_fn, audio_duration_sec
    )

    # Calentamiento previo: Ollama primero para reservar VRAM completa antes de cargar STT CUDA.
    warmup_start = time.perf_counter()
    for _ in range(max(0, warmup_turns)):
        warm_resp = llm_fn(DEFAULT_UTTERANCE_TEXT, profile)
        _ = vad_fn(sample_audio)
        _ = stt_fn(sample_audio)
        _ = tts_fn(warm_resp.oral_response, warm_resp.prosody_flags.rate)
    warmup_sec = time.perf_counter() - warmup_start

    vad_times: list[float] = []
    stt_times: list[float] = []
    llm_times: list[float] = []
    tts_times: list[float] = []
    total_times: list[float] = []

    for _ in range(num_turns):
        t0 = time.perf_counter()
        _ = vad_fn(sample_audio)
        t1 = time.perf_counter()

        transcript = stt_fn(sample_audio)
        t2 = time.perf_counter()

        response = llm_fn(transcript, profile)
        t3 = time.perf_counter()

        _ = tts_fn(response.oral_response, response.prosody_flags.rate)
        t4 = time.perf_counter()

        vad_times.append(t1 - t0)
        stt_times.append(t2 - t1)
        llm_times.append(t3 - t2)
        tts_times.append(t4 - t3)
        total_times.append(t4 - t0)

    mean_vad = float(np.mean(vad_times))
    mean_stt = float(np.mean(stt_times))
    mean_llm = float(np.mean(llm_times))
    mean_tts = float(np.mean(tts_times))
    mean_total = float(np.mean(total_times))
    p95_total = float(np.percentile(total_times, 95))
    rtf = mean_total / max(1e-6, effective_duration_sec)

    return {
        "num_turns": float(num_turns),
        "warmup_turns": float(max(0, warmup_turns)),
        "warmup_sec": round(warmup_sec, 4),
        "mean_t_vad_sec": round(mean_vad, 4),
        "mean_t_stt_sec": round(mean_stt, 4),
        "mean_t_llm_sec": round(mean_llm, 4),
        "mean_t_tts_sec": round(mean_tts, 4),
        "mean_total_sec": round(mean_total, 4),
        "p95_latency_sec": round(p95_total, 4),
        "rtf": round(rtf, 4),
        "target_p95_sec": LATENCY_P95_TARGET_SEC,
        "meets_target": float(p95_total < LATENCY_P95_TARGET_SEC),
    }


if __name__ == "__main__":
    results = run_latency_profile(num_turns=20)
    print("=== Perfilado de Latencia YARNA ===")
    for key, value in results.items():
        print(f"  {key}: {value}")
    if FALLBACK_REASONS:
        print("\n[AVISO] Etapas con respaldo simulado (su tiempo NO es real):")
        for stage, reason in FALLBACK_REASONS.items():
            print(f"  - {stage}: {reason}")
        print("  => Los resultados anteriores NO validan p95 < 1.8 s.")