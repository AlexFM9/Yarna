"""Tests de integración entre Capa 1 (UI), Capa 2 (FSM estricta) y Capa 3 (Audio)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


def _ensure_gradio_stub() -> None:
    """Inyecta un stub mínimo de `gradio` si el paquete no está instalado en el entorno."""
    if importlib.util.find_spec("gradio") is not None:
        return
    if "gradio" in sys.modules:
        return

    fake_gr = ModuleType("gradio")
    fake_gr.update = lambda **kwargs: {"__update__": True, **kwargs}
    fake_gr.themes = SimpleNamespace(Soft=lambda **kwargs: SimpleNamespace(**kwargs))
    fake_gr.Blocks = object
    sys.modules["gradio"] = fake_gr


_ensure_gradio_stub()

from src.audio.tts import PiperTTSEngine  # noqa: E402
from src.audio.vad import VoiceActivityDetector  # noqa: E402
from src.config import LEVEL_PARAMS, SAMPLE_RATE  # noqa: E402
from src.core.schemas import (  # noqa: E402
    CEFRLevel,
    CorrectionCategory,
    ProsodyFlags,
    SessionProfile,
    SocialRegister,
    TutorResponse,
    VisualCard,
)
from src.core.state_machine import StateMachine, SystemState  # noqa: E402
from src.ui import app as ui_app  # noqa: E402
from tests.eval_latency import run_latency_profile  # noqa: E402


class _StrictStateMachine(StateMachine):
    """Réplica exacta de la StateMachine estricta de la PR #2 para validar compatibilidad."""

    @property
    def is_input_locked(self) -> bool:
        return self._state in (SystemState.PROCESSING, SystemState.SPEAKING)

    def _transition(self, expected: SystemState, target: SystemState) -> SystemState:
        if self._state != expected:
            raise ValueError(
                f"Transición inválida: {self._state.value} -> {target.value}"
            )
        self._state = target
        return self._state

    def start_session(self) -> SystemState:
        return self._transition(SystemState.IDLE, SystemState.LISTENING)

    def on_speech_ended(self) -> SystemState:
        return self._transition(SystemState.LISTENING, SystemState.PROCESSING)

    def on_response_ready(self) -> SystemState:
        return self._transition(SystemState.PROCESSING, SystemState.SPEAKING)

    def on_playback_finished(self) -> SystemState:
        return self._transition(SystemState.SPEAKING, SystemState.LISTENING)

    def stop_session(self) -> SystemState:
        self._state = SystemState.IDLE
        return self._state


class TestUIAudioAndFSMIntegration(unittest.TestCase):
    """Valida los puntos de integración corregidos entre UI, Audio y Core."""

    @staticmethod
    def _build_session_with_strict_fsm() -> ui_app.UISessionState:
        session = ui_app.UISessionState()
        session.fsm = _StrictStateMachine()
        thread = session._create_thread(
            title="Pedir en una cafetería",
            folder="General",
            level_label="A2",
            register_mode=SocialRegister.EVERYDAY,
        )
        session.chats[thread.chat_id] = thread
        session.active_chat_id = thread.chat_id
        return session

    def test_run_pipeline_turn_uses_vad_trimming_and_unpacked_tts_tuple(self) -> None:
        """Comprueba que _run_pipeline_turn devuelve (sr, 1D ndarray) y recorta silencios."""
        session = self._build_session_with_strict_fsm()
        chat = session.active_chat
        assert chat is not None

        recorded_lengths: list[int] = []

        def fake_transcribe(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict:
            recorded_lengths.append(len(audio))
            return {"text": "I want a coffee"}

        session.vad = VoiceActivityDetector(sample_rate=SAMPLE_RATE, use_silero=False)
        session.stt = SimpleNamespace(transcribe=fake_transcribe)
        session.orchestrator = SimpleNamespace(
            process_turn=lambda text, profile: TutorResponse(
                transcript=text,
                oral_response="Sure, would you like milk with that?",
                visual_card=VisualCard(
                    correction="I would like a coffee.",
                    category=CorrectionCategory.PRAGMATICS,
                    explanation="Usa 'I would like' para sonar más cortés.",
                ),
                prosody_flags=ProsodyFlags(rate=0.80, pitch=0.0),
            )
        )
        tts = PiperTTSEngine(use_cuda=False, auto_download=False)
        tts.model_path = Path("missing.onnx")
        tts.config_path = Path("missing.onnx.json")
        session.tts = tts

        leading = np.zeros(int(1.2 * SAMPLE_RATE), dtype=np.float32)
        t = np.linspace(0.0, 0.5, int(0.5 * SAMPLE_RATE), endpoint=False)
        speech = (0.4 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
        trailing = np.zeros(int(1.2 * SAMPLE_RATE), dtype=np.float32)
        full_audio = np.concatenate([leading, speech, trailing])

        resp, tts_audio = ui_app._run_pipeline_turn(session, chat, full_audio)
        self.assertEqual(resp.transcript, "I want a coffee")
        self.assertEqual(len(recorded_lengths), 1)
        self.assertLess(recorded_lengths[0], full_audio.size)

        self.assertIsNotNone(tts_audio)
        assert tts_audio is not None
        self.assertIsInstance(tts_audio, tuple)
        self.assertEqual(tts_audio[0], SAMPLE_RATE)
        self.assertIsInstance(tts_audio[1], np.ndarray)
        self.assertEqual(tts_audio[1].dtype, np.float32)

    def test_strict_state_machine_transitions_do_not_raise_in_ui_handlers(self) -> None:
        """Verifica que cambiar de chat o reanudar con sesión ya activa no lanza ValueError."""
        session = self._build_session_with_strict_fsm()
        ui_app._safe_fsm_transition(session.fsm, "start_session")
        self.assertEqual(session.fsm.state, SystemState.LISTENING)

        # Llamadas repetidas a switch_chat_handler / resume_session_handler estando en LISTENING
        chat = session.active_chat
        assert chat is not None
        ui_app.switch_chat_handler(chat.chat_id, session)
        self.assertEqual(session.fsm.state, SystemState.LISTENING)

        ui_app.resume_session_handler(session)
        self.assertEqual(session.fsm.state, SystemState.LISTENING)

        # Transición desde SPEAKING hacia nuevo chat mediante _safe_fsm_transition
        session.fsm.on_speech_ended()
        session.fsm.on_response_ready()
        self.assertEqual(session.fsm.state, SystemState.SPEAKING)
        ui_app.switch_chat_handler(chat.chat_id, session)
        self.assertEqual(session.fsm.state, SystemState.LISTENING)

    def test_process_turn_handler_releases_mic_when_tts_is_none_and_locks_with_audio(self) -> None:
        """Sin audio TTS el micrófono queda interactivo; con audio TTS queda bloqueado."""
        session = self._build_session_with_strict_fsm()
        ui_app._safe_fsm_transition(session.fsm, "start_session")

        sample_pcm = (
            SAMPLE_RATE,
            (0.2 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 0.3, int(0.3 * SAMPLE_RATE)))).astype(
                np.float32
            ),
        )

        # Caso 1: sin audio TTS (simulación) -> debe volver a LISTENING e interactive=True
        orig_runner = ui_app._run_pipeline_turn
        try:
            ui_app._run_pipeline_turn = lambda sess, ch, aud: (
                TutorResponse(
                    transcript="Hello",
                    oral_response="Hi there!",
                    visual_card=VisualCard(category=CorrectionCategory.OK),
                    prosody_flags=ProsodyFlags(rate=0.8),
                ),
                None,
            )
            res_no_audio = ui_app.process_turn_handler(sample_pcm, session)
            self.assertEqual(session.fsm.state, SystemState.LISTENING)
            self.assertIsNone(res_no_audio[2])
            self.assertTrue(res_no_audio[6]["interactive"])

            # Caso 2: con audio TTS -> debe quedar en SPEAKING e interactive=False (Input Lock)
            ui_app._run_pipeline_turn = lambda sess, ch, aud: (
                TutorResponse(
                    transcript="Hello",
                    oral_response="Hi there!",
                    visual_card=VisualCard(category=CorrectionCategory.OK),
                    prosody_flags=ProsodyFlags(rate=0.8),
                ),
                (SAMPLE_RATE, np.zeros(1600, dtype=np.float32)),
            )
            res_with_audio = ui_app.process_turn_handler(sample_pcm, session)
            self.assertEqual(session.fsm.state, SystemState.SPEAKING)
            self.assertIsNotNone(res_with_audio[2])
            self.assertEqual(res_with_audio[2][1].dtype, np.int16)
            self.assertFalse(res_with_audio[6]["interactive"])
        finally:
            ui_app._run_pipeline_turn = orig_runner

    def test_check_silence_timeout_sends_once_and_stops_spam(self) -> None:
        """Verifica que el tutor envía 1 único reenganche tras el umbral (>1 min) y no spamea."""
        session = self._build_session_with_strict_fsm()
        ui_app._safe_fsm_transition(session.fsm, "start_session")
        chat = session.active_chat
        assert chat is not None
        timeout = float(LEVEL_PARAMS[chat.profile.level.value]["silence_timeout_sec"])
        self.assertGreaterEqual(timeout, 60.0)
        session.last_activity_ts = time.monotonic() - (timeout + 5.0)

        res1 = ui_app.check_silence_timeout(session)
        self.assertTrue(chat.reengagement_sent)
        self.assertEqual(len(chat.messages), 1)
        self.assertIs(res1[0], session)

        # Siguientes ticks sin respuesta del alumno no deben añadir más mensajes ni repintar.
        res2 = ui_app.check_silence_timeout(session)
        res3 = ui_app.check_silence_timeout(session)
        self.assertEqual(len(chat.messages), 1)
        self.assertEqual(res2[0], ui_app._skip())
        self.assertEqual(res3[0], ui_app._skip())

    def test_resample_48k_and_multichat_history_sync(self) -> None:
        """Verifica re-muestreo antialiasing 48k -> 16k y sincronización de historial al cambiar chat."""
        audio_48k = (0.3 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 1.0, 48000))).astype(
            np.float32
        )
        pcm_16k = ui_app._ensure_audio_16k_mono((48000, audio_48k))
        self.assertIsNotNone(pcm_16k)
        assert pcm_16k is not None
        self.assertEqual(pcm_16k.size, SAMPLE_RATE)

        session = self._build_session_with_strict_fsm()
        loaded_turns: list[list[tuple[str, str]]] = []
        session.orchestrator = SimpleNamespace(
            load_history=lambda turns: loaded_turns.append(list(turns)),
            reset_history=lambda: loaded_turns.append([]),
        )
        chat_b = session._create_thread(
            title="Entrevista",
            folder="Trabajo y Estudios",
            level_label="B2",
            register_mode=SocialRegister.FORMAL,
        )
        chat_b.messages.append(
            ui_app.ChatMessage(sender="user", text="Hello", timestamp="10:00")
        )
        chat_b.messages.append(
            ui_app.ChatMessage(sender="tutor", text="Hi! Tell me about yourself.", timestamp="10:00")
        )
        session.chats[chat_b.chat_id] = chat_b

        res = ui_app.switch_chat_handler(chat_b.chat_id, session)
        self.assertEqual(loaded_turns[-1], [("Hello", "Hi! Tell me about yourself.")])
        self.assertEqual(len(res), 7)
        self.assertTrue(res[5]["interactive"])

    def test_eval_latency_profile_runs_cleanly(self) -> None:
        """Comprueba que eval_latency.py ejecuta sin errores con las firmas reales de Capa 3."""
        mock_settings = ui_app.Settings(llm_provider="mock", whisper_device="cpu")
        with patch("tests.eval_latency.Settings", return_value=mock_settings):
            metrics = run_latency_profile(num_turns=2, audio_duration_sec=0.5, warmup_turns=0)
        self.assertEqual(metrics["num_turns"], 2.0)
        self.assertIn("p95_latency_sec", metrics)
        self.assertIn("rtf", metrics)

    def test_ui_empty_transcript_prompt_and_autoscroll_container(self) -> None:
        """Silencio no crea burbuja/tarjeta vacía, prompt STT está en inglés y chat usa wa-chat-messages."""
        self.assertEqual(
            ui_app._build_stt_initial_prompt("Pedir en una cafetería"),
            "Ordering food and drinks at a coffee shop in English.",
        )

        session = self._build_session_with_strict_fsm()
        ui_app._safe_fsm_transition(session.fsm, "start_session")
        chat = session.active_chat
        assert chat is not None
        sample_pcm = (
            SAMPLE_RATE,
            (0.2 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 0.3, int(0.3 * SAMPLE_RATE)))).astype(
                np.float32
            ),
        )

        orig_runner = ui_app._run_pipeline_turn
        try:
            ui_app._run_pipeline_turn = lambda sess, ch, aud: (
                TutorResponse(
                    transcript="",
                    oral_response="Sorry, I didn't hear anything.",
                    visual_card=VisualCard(),
                    prosody_flags=ProsodyFlags(rate=0.8),
                ),
                None,
            )
            res = ui_app.process_turn_handler(sample_pcm, session)
        finally:
            ui_app._run_pipeline_turn = orig_runner

        self.assertEqual(len(chat.error_cards), 0)
        self.assertEqual(len(chat.messages), 1)
        self.assertEqual(chat.messages[0].sender, "tutor")
        self.assertIn("wa-chat-messages", res[3])

    def test_silence_timer_is_one_shot_and_css_disables_pending_flicker(self) -> None:
        """El timer solo se activa en LISTENING antes del reenganche y el CSS bloquea .pending."""
        self.assertIn(".no-flicker-html", ui_app.CUSTOM_CSS)

        session = self._build_session_with_strict_fsm()
        chat = session.active_chat
        assert chat is not None

        def _timer_props(res: object) -> tuple[object, object]:
            if isinstance(res, dict):
                return res.get("active"), res.get("value")
            return getattr(res, "active", None), getattr(res, "value", None)

        # En IDLE debe estar apagado
        active_idle, _ = _timer_props(ui_app._sync_silence_timer(session))
        self.assertFalse(active_idle)

        # En LISTENING y sin reenganche debe activarse con timeout + 0.35 s
        ui_app._safe_fsm_transition(session.fsm, "start_session")
        expected_timeout = float(LEVEL_PARAMS["A2"]["silence_timeout_sec"]) + 0.35
        active_listen, value_listen = _timer_props(ui_app._sync_silence_timer(session))
        self.assertTrue(active_listen)
        self.assertAlmostEqual(float(value_listen), expected_timeout, places=2)

        # Al pulsar Grabar, _on_recording_start pausa el timer para no interrumpir al alumno
        rec_status, rec_timer = ui_app._on_recording_start(session)
        self.assertIn("Grabando", rec_status)
        active_rec, _ = _timer_props(rec_timer)
        self.assertFalse(active_rec)

        # Tras enviar el único reenganche, el timer queda apagado
        chat.reengagement_sent = True
        active_after_reeng, _ = _timer_props(ui_app._sync_silence_timer(session))
        self.assertFalse(active_after_reeng)

        # En SPEAKING debe quedar apagado aunque reengagement_sent sea False
        chat.reengagement_sent = False
        session.fsm.on_speech_ended()
        session.fsm.on_response_ready()
        active_speaking, _ = _timer_props(ui_app._sync_silence_timer(session))
        self.assertFalse(active_speaking)

        if importlib.util.find_spec("gradio") is not None:
            demo = ui_app.build_app()
            self.assertIsNotNone(demo)

    def test_run_pipeline_turn_overlaps_tts_via_on_oral_ready_once(self) -> None:
        """Si on_oral_ready dispara TTS temprano, _run_pipeline_turn no vuelve a sintetizar."""
        session = self._build_session_with_strict_fsm()
        chat = session.active_chat
        assert chat is not None

        tts_calls: list[tuple[str, float]] = []

        def fake_process_turn(text: str, profile: SessionProfile, on_oral_ready=None) -> TutorResponse:
            if on_oral_ready is not None:
                on_oral_ready("Sure, coming right up!", 0.80)
            return TutorResponse(
                transcript=text,
                oral_response="Sure, coming right up!",
                visual_card=VisualCard(),
                prosody_flags=ProsodyFlags(rate=0.80, pitch=0.0),
            )

        def fake_synthesize(text: str, rate: float = 1.0) -> tuple[int, np.ndarray]:
            tts_calls.append((text, rate))
            return SAMPLE_RATE, np.ones(800, dtype=np.float32) * 0.1

        session.vad = VoiceActivityDetector(sample_rate=SAMPLE_RATE, use_silero=False)
        session.stt = SimpleNamespace(transcribe=lambda audio, sample_rate=SAMPLE_RATE, initial_prompt=None: {"text": "Coffee please"})
        session.orchestrator = SimpleNamespace(process_turn=fake_process_turn)
        session.tts = SimpleNamespace(synthesize=fake_synthesize)

        speech = (0.3 * np.sin(2.0 * np.pi * 300.0 * np.linspace(0.0, 0.4, int(0.4 * SAMPLE_RATE)))).astype(
            np.float32
        )
        resp, tts_audio = ui_app._run_pipeline_turn(session, chat, speech)
        self.assertEqual(resp.oral_response, "Sure, coming right up!")
        self.assertIsNotNone(tts_audio)
        self.assertEqual(tts_calls, [("Sure, coming right up!", 0.80)])

    def test_light_theme_init_and_native_tts_autoplay_config(self) -> None:
        """Verifica modo claro inicial, autoplay nativo TTS y CSS de botones acotado."""
        self.assertIn("classList.remove('dark')", ui_app.INIT_THEME_JS)
        self.assertIn("☀️ Claro", ui_app.INIT_THEME_JS)
        self.assertIn("yarna-tts-audio", ui_app.AUTOPLAY_TTS_JS)
        self.assertIn(".play()", ui_app.AUTOPLAY_TTS_JS)
        self.assertNotIn(".gradio-container button", ui_app.CUSTOM_CSS)
        self.assertIn(".wa-action-btn", ui_app.CUSTOM_CSS)

        if importlib.util.find_spec("gradio") is not None:
            demo = ui_app.build_app()
            tts_blocks = [
                b
                for b in demo.blocks.values()
                if getattr(b, "elem_id", None) == "yarna-tts-audio"
            ]
            self.assertEqual(len(tts_blocks), 1)
            self.assertTrue(getattr(tts_blocks[0], "autoplay", False))

    def test_error_cards_only_show_warnings_not_ok_turns(self) -> None:
        """El panel derecho solo acumula y muestra tarjetas de error o aviso, nunca turnos OK."""
        session = self._build_session_with_strict_fsm()
        ui_app._safe_fsm_transition(session.fsm, "start_session")
        chat = session.active_chat
        assert chat is not None
        sample_pcm = (
            SAMPLE_RATE,
            (0.2 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 0.3, int(0.3 * SAMPLE_RATE)))).astype(
                np.float32
            ),
        )

        turns = [
            TutorResponse(
                transcript="Hello, I would like a coffee.",
                oral_response="Sure, what size?",
                visual_card=VisualCard(category=CorrectionCategory.OK),
                prosody_flags=ProsodyFlags(rate=0.8),
            ),
            TutorResponse(
                transcript="Yesterday I go there.",
                oral_response="You went there yesterday!",
                visual_card=VisualCard(
                    correction="Yesterday I went there.",
                    category=CorrectionCategory.GRAMMAR,
                    explanation="Usa 'went' en pasado.",
                ),
                prosody_flags=ProsodyFlags(rate=0.8),
            ),
            TutorResponse(
                transcript="Give me the menu now.",
                oral_response="Of course, here you go.",
                visual_card=VisualCard(
                    correction="Could I have the menu, please?",
                    category=CorrectionCategory.PRAGMATICS,
                    explanation="Suaviza la petición.",
                ),
                prosody_flags=ProsodyFlags(rate=0.8),
            ),
        ]

        orig_runner = ui_app._run_pipeline_turn
        try:
            idx = {"i": 0}

            def _fake_turn(sess, ch, aud):
                resp = turns[idx["i"]]
                idx["i"] += 1
                return resp, None

            ui_app._run_pipeline_turn = _fake_turn

            res_ok = ui_app.process_turn_handler(sample_pcm, session)
            self.assertEqual(len(chat.error_cards), 0)
            self.assertNotIn("ADECUADO", res_ok[4])

            res_grammar = ui_app.process_turn_handler(sample_pcm, session)
            self.assertEqual(len(chat.error_cards), 1)
            self.assertIn("Tarjeta #1", res_grammar[4])
            self.assertNotIn("ADECUADO", res_grammar[4])

            res_prag = ui_app.process_turn_handler(sample_pcm, session)
            self.assertEqual(len(chat.error_cards), 2)
            self.assertIn("Tarjeta #2", res_prag[4])
            self.assertNotIn("ADECUADO", res_prag[4])
        finally:
            ui_app._run_pipeline_turn = orig_runner


if __name__ == "__main__":
    unittest.main()
