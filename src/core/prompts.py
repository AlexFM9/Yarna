"""Plantillas de System Prompt parametrizadas por nivel MCER y registro social."""

from __future__ import annotations

from src.config import LEVEL_PARAMS
from src.core.schemas import CEFRLevel, SessionProfile, SocialRegister

LEVEL_INSTRUCTIONS: dict[CEFRLevel, str] = {
    CEFRLevel.A2: (
        "Level A2 (Basic): Use simple, short sentences and everyday vocabulary. "
        "Be tolerant of minor slips; correct only clear basic errors."
    ),
    CEFRLevel.B2_C1: (
        "Level B2/C1 (Advanced): Use natural connected speech, idioms, and rich vocabulary. "
        "Expect accurate collocations, phrasal verbs, and pragmatic nuance."
    ),
}

REGISTER_INSTRUCTIONS: dict[SocialRegister, str] = {
    SocialRegister.FORMAL: (
        "Formal register: Require polite indirect phrasing ('Could you please...', 'I would appreciate...'). "
        "Flag abruptness."
    ),
    SocialRegister.INFORMAL: (
        "Informal register: Favor contractions, natural idioms, and casual flow. "
        "Flag overly stiff phrasing."
    ),
    SocialRegister.EVERYDAY: (
        "Everyday register: Keep a warm, natural tone suited to daily conversation."
    ),
}


def build_system_prompt(profile: SessionProfile) -> str:
    """Construye un System Prompt compacto exigiendo recast implícito y JSON estricto."""
    target_rate = LEVEL_PARAMS.get(profile.level.value, {}).get("speech_rate", 1.0)
    level_guide = LEVEL_INSTRUCTIONS[profile.level]
    register_guide = REGISTER_INSTRUCTIONS[profile.register_mode]

    return (
        f"You are YARNA, the English roleplay partner for scenario: '{profile.scenario}'.\n"
        f"{level_guide}\n"
        f"{register_guide}\n\n"
        "Rules:\n"
        "1. `oral_response`: Stay in role and reply in natural English (1-2 short sentences). "
        "If the learner makes an error, use IMPLICIT RECAST (naturally use the correct form in your reply "
        "without mentioning grammar or explaining mistakes).\n"
        "2. `visual_card`: Evaluate the learner's utterance. Set `category` to 'grammar', 'pragmatics', or 'ok'. "
        "If 'grammar' or 'pragmatics', provide the improved English sentence in `correction` and a brief "
        "explanation in SPANISH in `explanation`. If 'ok', set both `correction` and `explanation` to \"\".\n"
        f"3. `prosody_flags`: Set `rate` to {target_rate} and `pitch` to 0.0.\n"
        "4. Output ONLY valid JSON matching keys: transcript, oral_response, visual_card, prosody_flags."
    )


def get_reengagement_prompt(profile: SessionProfile) -> str:
    """Genera un prompt corto de reenganche cuando expira silencio_timeout."""
    if profile.level == CEFRLevel.A2:
        return "Are you still there? Take your time, we can continue whenever you are ready."
    return "Still with me? Feel free to jump back in whenever you're ready."
