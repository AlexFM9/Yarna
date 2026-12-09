"""Tests unitarios del Bloque 2 (Capa 2: schemas, state_machine, prompts, orchestrator)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.config import Settings
from src.core import (
    CEFRLevel,
    CognitiveOrchestrator,
    CorrectionCategory,
    ProsodyFlags,
    SessionProfile,
    SocialRegister,
    StateMachine,
    SystemState,
    TutorResponse,
    VisualCard,
    build_system_prompt,
    get_reengagement_prompt,
)
from src.core.orchestrator import (
    CONTINGENCY_ORAL_RESPONSE,
    _extract_complete_json_string_field,
)


# --- 1. Schemas ---


def test_tutor_response_defaults_and_validation() -> None:
    resp = TutorResponse(oral_response="Hello there!")
    assert resp.transcript == ""
    assert resp.visual_card == VisualCard()
    assert resp.prosody_flags == ProsodyFlags()

    with pytest.raises(ValidationError):
        TutorResponse(oral_response="")

    with pytest.raises(ValidationError):
        ProsodyFlags(rate=2.0)


# --- 2. StateMachine ---


def test_state_machine_full_cycle_and_input_lock() -> None:
    sm = StateMachine()
    assert sm.state == SystemState.IDLE
    assert sm.is_input_locked is False

    assert sm.start_session() == SystemState.LISTENING
    assert sm.is_input_locked is False

    assert sm.on_speech_ended() == SystemState.PROCESSING
    assert sm.is_input_locked is True

    assert sm.on_response_ready() == SystemState.SPEAKING
    assert sm.is_input_locked is True

    assert sm.on_playback_finished() == SystemState.LISTENING
    assert sm.is_input_locked is False

    assert sm.stop_session() == SystemState.IDLE
    assert sm.is_input_locked is False


def test_state_machine_invalid_transitions_raise_value_error() -> None:
    sm = StateMachine()
    with pytest.raises(ValueError):
        sm.on_speech_ended()
    with pytest.raises(ValueError):
        sm.on_response_ready()
    with pytest.raises(ValueError):
        sm.on_playback_finished()

    sm.start_session()
    with pytest.raises(ValueError):
        sm.start_session()


# --- 3. Prompts ---


def test_build_system_prompt_includes_profile_params() -> None:
    profile = SessionProfile(
        level=CEFRLevel.B2_C1,
        register_mode=SocialRegister.FORMAL,
        scenario="Entrevista de trabajo",
    )
    prompt = build_system_prompt(profile)
    assert "Entrevista de trabajo" in prompt
    assert "B2/C1" in prompt
    assert "Formal" in prompt
    assert "1.05" in prompt

    compact_prompt = build_system_prompt(profile, compact_schema=True)
    assert "Entrevista de trabajo" in compact_prompt
    assert "B2/C1" in compact_prompt
    assert "reply" in compact_prompt
    assert "category" in compact_prompt


def test_reengagement_prompt_varies_by_level() -> None:
    p_a2 = get_reengagement_prompt(SessionProfile(level=CEFRLevel.A2))
    p_b2 = get_reengagement_prompt(SessionProfile(level=CEFRLevel.B2_C1))
    assert p_a2 != p_b2
    assert len(p_a2) > 0 and len(p_b2) > 0


# --- 4. CognitiveOrchestrator ---


def test_orchestrator_rejects_unsupported_provider() -> None:
    with pytest.raises(ValueError):
        CognitiveOrchestrator(Settings(llm_provider="desconocido"))


def test_orchestrator_mock_turn_and_history_window() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock", max_history_turns=2))
    profile = SessionProfile(level=CEFRLevel.A2)

    for i in range(3):
        resp = orch.process_turn(f"Hello turn {i}", profile)
        assert resp.transcript == f"Hello turn {i}"
        assert resp.prosody_flags.rate == 0.8

    # max_history_turns=2 -> 4 mensajes (2 user + 2 assistant)
    assert len(orch._history) == 4
    assert orch._history[0]["content"] == "Hello turn 1"

    orch.reset_history()
    assert len(orch._history) == 0


def test_orchestrator_parses_markdown_json_and_preserves_exact_transcript() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile(level=CEFRLevel.B2_C1)
    wrapped = (
        "```json\n"
        + json.dumps(
            {
                "transcript": "texto alterado por el llm",
                "oral_response": "Sure, I'd be happy to help you with that.",
                "visual_card": {
                    "correction": "Could you help me?",
                    "category": "pragmatics",
                    "explanation": "Usa una forma más cortés.",
                },
                "prosody_flags": {"rate": 1.05, "pitch": 0.0},
            }
        )
        + "\n```"
    )

    with patch.object(orch, "_call_llm", return_value=wrapped):
        resp = orch.process_turn("Help me now", profile)

    assert resp.transcript == "Help me now"
    assert resp.oral_response == "Sure, I'd be happy to help you with that."
    assert resp.visual_card.category == CorrectionCategory.PRAGMATICS


def test_orchestrator_graceful_degradation_on_broken_visual_card() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile(level=CEFRLevel.A2)
    broken_card_json = json.dumps(
        {
            "oral_response": "I went to the park yesterday too!",
            "visual_card": {"category": "categoria_invalida"},
            "prosody_flags": {"rate": 99.0},
        }
    )

    with patch.object(orch, "_call_llm", return_value=broken_card_json):
        resp = orch.process_turn("I goed to the park", profile)

    assert resp.oral_response == "I went to the park yesterday too!"
    assert resp.visual_card == VisualCard()
    assert resp.prosody_flags.rate == 0.8


def test_orchestrator_retries_once_then_returns_contingency() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile(level=CEFRLevel.A2)

    with patch.object(orch, "_call_llm", return_value="no es json") as mock_call:
        resp = orch.process_turn("Hello", profile)

    assert mock_call.call_count == 2
    assert resp.oral_response == CONTINGENCY_ORAL_RESPONSE
    assert resp.prosody_flags.rate == 0.8
    assert len(orch._history) == 0


def test_orchestrator_empty_transcript_skips_llm() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile()

    with patch.object(orch, "_call_llm") as mock_call:
        resp = orch.process_turn("   ", profile)

    mock_call.assert_not_called()
    assert resp.oral_response == CONTINGENCY_ORAL_RESPONSE


def test_orchestrator_load_history_and_warmup() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock", max_history_turns=1))
    orch.load_history([("Turn 1 user", "Turn 1 tutor"), ("Turn 2 user", "Turn 2 tutor")])
    assert len(orch._history) == 2
    assert orch._history[0]["content"] == "Turn 2 user"
    assert orch._history[1]["content"] == "Turn 2 tutor"
    orch.warmup()


def test_orchestrator_cleans_false_positive_visual_card() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile(level=CEFRLevel.A2)
    false_error_json = json.dumps(
        {
            "oral_response": "Sure, coming right up!",
            "visual_card": {
                "correction": "I would like a coffee.",
                "category": "grammar",
                "explanation": "Falsa corrección.",
            },
            "prosody_flags": {"rate": 0.8, "pitch": 0.0},
        }
    )

    with patch.object(orch, "_call_llm", return_value=false_error_json):
        resp = orch.process_turn("I would like a coffee", profile)

    assert resp.visual_card.category == CorrectionCategory.OK
    assert resp.visual_card.correction == ""
    assert resp.visual_card.explanation == ""


def test_orchestrator_parses_compact_ollama_json() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile(level=CEFRLevel.B2_C1)
    compact_grammar_json = json.dumps(
        {
            "reply": "I went to the office early too.",
            "category": "grammar",
            "correction": "I went to work yesterday.",
            "explanation": "Usa el pasado 'went'.",
        }
    )

    with patch.object(orch, "_call_llm", return_value=compact_grammar_json):
        resp = orch.process_turn("I go to work yesterday", profile)

    assert resp.transcript == "I go to work yesterday"
    assert resp.oral_response == "I went to the office early too."
    assert resp.visual_card.category == CorrectionCategory.GRAMMAR
    assert resp.visual_card.correction == "I went to work yesterday."
    assert resp.prosody_flags.rate == 1.05

    compact_ok_json = json.dumps({"reply": "Sure!", "category": "ok"})
    with patch.object(orch, "_call_llm", return_value=compact_ok_json):
        resp_ok = orch.process_turn("I would like a coffee.", profile)

    assert resp_ok.oral_response == "Sure!"
    assert resp_ok.visual_card == VisualCard()


def test_orchestrator_cleans_empty_non_ok_visual_card() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile(level=CEFRLevel.A2)
    empty_non_ok = json.dumps(
        {
            "oral_response": "Sounds great!",
            "visual_card": {
                "correction": "",
                "category": "grammar",
                "explanation": "",
            },
        }
    )

    with patch.object(orch, "_call_llm", return_value=empty_non_ok):
        resp = orch.process_turn("Sounds good", profile)

    assert resp.visual_card == VisualCard()


def test_extract_complete_json_string_field_and_streaming_callback() -> None:
    assert _extract_complete_json_string_field('{"reply":"Incomplete text', "reply") is None
    assert (
        _extract_complete_json_string_field(
            '{"reply":"Oh, \\"hi\\"!","category":"ok"}', "reply"
        )
        == 'Oh, "hi"!'
    )

    orch = CognitiveOrchestrator(Settings(llm_provider="ollama"))
    profile = SessionProfile(level=CEFRLevel.A2)
    chunks = [
        {"message": {"content": '{"category":"ok","correction":"","explanation":""'}},
        {"message": {"content": ',"reply":"What kind'}},
        {"message": {"content": ' of coffee?"}'}},
    ]
    received: list[tuple[str, float]] = []

    class FakeClient:
        def chat(self, **kwargs: object):
            assert kwargs.get("stream") is True
            return iter(chunks)

    with patch.object(orch, "_get_client", return_value=FakeClient()):
        resp = orch.process_turn(
            "I would like a coffee",
            profile,
            on_oral_ready=lambda text, rate: received.append((text, rate)),
        )

    assert received == [("What kind of coffee?", 0.8)]
    assert resp.oral_response == "What kind of coffee?"
    assert resp.visual_card == VisualCard()


def test_ollama_compact_schema_prioritizes_category_and_requires_four_fields() -> None:
    from src.core.orchestrator import _OLLAMA_RESPONSE_SCHEMA

    props = list(_OLLAMA_RESPONSE_SCHEMA["properties"].keys())
    assert props == ["category", "correction", "explanation", "reply"]
    assert set(_OLLAMA_RESPONSE_SCHEMA["required"]) == {
        "category",
        "reply",
        "correction",
        "explanation",
    }


def test_orchestrator_discards_correction_leaking_oral_reply() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile(level=CEFRLevel.A2)
    leaked = json.dumps(
        {
            "category": "grammar",
            "correction": "I'm not really sure what my daily routine is like at home.",
            "explanation": "Usa 'not really sure' en lugar de 'don't really have'.",
            "reply": "I'm not really sure what my daily routine is like at home.",
        }
    )

    with patch.object(orch, "_call_llm", return_value=leaked):
        resp = orch.process_turn(
            "What is your daily routine when you stay home?", profile
        )

    assert resp.oral_response == "I'm not really sure what my daily routine is like at home."
    assert resp.visual_card == VisualCard()


def test_orchestrator_discards_spanish_text_in_correction_and_tutor_answer_flip() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile(level=CEFRLevel.A2)

    spanish_in_correction = json.dumps(
        {
            "category": "grammar",
            "correction": "Usa 'went' en pasado con 'yesterday'.",
            "explanation": "",
            "reply": "Oh, you went there yesterday!",
        }
    )
    with patch.object(orch, "_call_llm", return_value=spanish_in_correction):
        resp1 = orch.process_turn("Yesterday I go there.", profile)
    assert resp1.visual_card == VisualCard()

    flipped_perspective = json.dumps(
        {
            "category": "grammar",
            "correction": "I can give you a coffee; are you hungry?",
            "explanation": "Usa 'a' en lugar de 'one'.",
            "reply": "Sure, here is a coffee!",
        }
    )
    with patch.object(orch, "_call_llm", return_value=flipped_perspective):
        resp2 = orch.process_turn(
            "Can you give me one coffee because I didn't eat breakfast?",
            profile,
        )
    assert resp2.visual_card == VisualCard()


def test_orchestrator_strips_hallucinated_quote_in_explanation() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile(level=CEFRLevel.A2)

    partial_hallucination = json.dumps(
        {
            "category": "grammar",
            "correction": "Do you like playing football or watching movies?",
            "explanation": "Se usan 'playing' y 'watching', no 'play' y 'watch'. También se usa 'or' en lugar de 'and'.",
            "reply": "I prefer watching movies!",
        }
    )
    with patch.object(orch, "_call_llm", return_value=partial_hallucination):
        resp1 = orch.process_turn("Do you like play football or you prefer watch movies?", profile)

    assert resp1.visual_card.category == CorrectionCategory.GRAMMAR
    assert resp1.visual_card.explanation == "Se usan 'playing' y 'watching', no 'play' y 'watch'."

    total_hallucination = json.dumps(
        {
            "category": "grammar",
            "correction": "What is your daily routine at home?",
            "explanation": "Usa 'routine' en lugar de 'homework'.",
            "reply": "At home I read books.",
        }
    )
    with patch.object(orch, "_call_llm", return_value=total_hallucination):
        resp2 = orch.process_turn("What is your daily job at home?", profile)

    assert resp2.visual_card.category == CorrectionCategory.GRAMMAR
    assert resp2.visual_card.explanation == (
        "Revisa la estructura sugerida para que la frase sea correcta y natural en inglés."
    )


def test_orchestrator_discards_noop_capitalization_and_low_overlap_rewrites() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile(level=CEFRLevel.A2)

    noop_cap = json.dumps(
        {
            "category": "grammar",
            "correction": "Hello! How are you today?",
            "explanation": "Usa 'How are you?' en lugar de 'how are you'.",
            "reply": "Hello! I'm fine, thank you for asking.",
        }
    )
    with patch.object(orch, "_call_llm", return_value=noop_cap):
        r1 = orch.process_turn("I said hello, how are you?", profile)
    assert r1.visual_card == VisualCard()

    low_overlap = json.dumps(
        {
            "category": "grammar",
            "correction": "We both know that, don't we?",
            "explanation": "Usa 'that' para introducir una afirmación y evita la concordancia con 'you'.",
            "reply": "Yes, we both do.",
        }
    )
    with patch.object(orch, "_call_llm", return_value=low_overlap):
        r2 = orch.process_turn("I know, so are you.", profile)
    assert r2.visual_card == VisualCard()


def test_orchestrator_catches_classic_spanish_l2_calques_when_llm_misses() -> None:
    orch = CognitiveOrchestrator(Settings(llm_provider="mock"))
    profile = SessionProfile(level=CEFRLevel.A2)

    ok_age = json.dumps(
        {
            "category": "ok",
            "correction": "",
            "explanation": "",
            "reply": "Nice! What do you study?",
        }
    )
    with patch.object(orch, "_call_llm", return_value=ok_age):
        r1 = orch.process_turn("I have 22 years old and I live in Spain.", profile)
    assert r1.visual_card.category == CorrectionCategory.GRAMMAR
    assert r1.visual_card.correction == "I am 22 years old and I live in Spain."
    assert "to be" in r1.visual_card.explanation

    with patch.object(orch, "_call_llm", return_value=ok_age):
        r2 = orch.process_turn("I am agree with you.", profile)
    assert r2.visual_card.category == CorrectionCategory.GRAMMAR
    assert r2.visual_card.correction == "I agree with you."