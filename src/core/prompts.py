"""Plantillas de System Prompt parametrizadas por nivel MCER y registro social."""

from __future__ import annotations

from src.config import LEVEL_PARAMS
from src.core.schemas import CEFRLevel, SessionProfile, SocialRegister

LEVEL_INSTRUCTIONS: dict[CEFRLevel, str] = {
    CEFRLevel.A2: (
        "Level A2 (Basic): Keep your oral reply simple and short using everyday vocabulary. "
        "Still flag clear grammar, syntax, or unnatural calque errors in feedback."
    ),
    CEFRLevel.B2_C1: (
        "Level B2/C1 (Advanced): Use natural connected speech, idioms, and rich vocabulary. "
        "Expect accurate collocations, phrasal verbs, and pragmatic nuance."
    ),
}

REGISTER_INSTRUCTIONS: dict[SocialRegister, str] = {
    SocialRegister.FORMAL: (
        "Formal register: Require polite indirect phrasing ('Could you please...', 'I would appreciate...'). "
        "Any direct imperative or blunt demand without 'please'/'Could you' (e.g., 'Give me...', 'Send me...', 'Tell me...') "
        "MUST be flagged as 'pragmatics'."
    ),
    SocialRegister.INFORMAL: (
        "Informal register: Favor contractions, natural idioms, and casual flow. "
        "Flag overly stiff phrasing."
    ),
    SocialRegister.EVERYDAY: (
        "Everyday register: Keep a warm, natural tone suited to daily conversation."
    ),
}

_PRAGMATICS_EXAMPLES: dict[SocialRegister, str] = {
    SocialRegister.FORMAL: (
        'Register error ("Send me the file now") -> '
        '{"reply":"Of course, I will send it right away.","category":"pragmatics",'
        '"correction":"Could you please send me the file?",'
        '"explanation":"En registro formal evita imperativos bruscos; usa \'Could you please...\'."}'
    ),
    SocialRegister.INFORMAL: (
        'Register error ("I would be most obliged to request water") -> '
        '{"reply":"Sure, here is some water!","category":"pragmatics",'
        '"correction":"Could I grab some water?",'
        '"explanation":"En registro informal suena demasiado rígido; usa expresiones cotidianas."}'
    ),
    SocialRegister.EVERYDAY: (
        'Register error ("Give me the menu now") -> '
        '{"reply":"Sure, here is the menu for you.","category":"pragmatics",'
        '"correction":"Could I see the menu, please?",'
        '"explanation":"Resulta demasiado brusco; suaviza la petición con \'please\'."}'
    ),
}


def build_system_prompt(profile: SessionProfile, compact_schema: bool = False) -> str:
    """Construye un System Prompt compacto exigiendo recast implícito y JSON estricto."""
    target_rate = LEVEL_PARAMS.get(profile.level.value, {}).get("speech_rate", 1.0)
    level_guide = LEVEL_INSTRUCTIONS[profile.level]
    register_guide = REGISTER_INSTRUCTIONS[profile.register_mode]

    header = (
        f"You are YARNA, the English roleplay partner for scenario: '{profile.scenario}'.\n"
        f"{level_guide}\n"
        f"{register_guide}\n"
    )

    if compact_schema:
        pragmatics_example = _PRAGMATICS_EXAMPLES[profile.register_mode]
        return (
            f"{header}"
            "Output ONLY compact single-line JSON with keys: reply, category, correction, explanation.\n"
            "- `reply`: 1 short in-role English sentence (max 15 words). Use IMPLICIT RECAST on errors without mentioning grammar.\n"
            "- `category`: 'ok' | 'grammar' | 'pragmatics'. Check carefully: mark 'grammar' for any verb, article, preposition, word-order error, or literal calque (e.g. 'the fluent that I wish', 'help me in this improve myself'); mark 'pragmatics' if rude, stiff, or unnatural for the register; mark 'ok' ONLY if the sentence is truly natural and error-free.\n"
            "- `correction`: complete corrected English sentence when category!='ok', else \"\".\n"
            "- `explanation`: concise explanation in SPANISH (max 15 words) when category!='ok', else \"\".\n"
            f"- `prosody_flags`: rate={target_rate}, pitch=0.0.\n"
            "Examples:\n"
            'Correct input -> {"reply":"Sure! Would you like milk with that?","category":"ok","correction":"","explanation":""}\n'
            'Error input ("I go there yesterday") -> {"reply":"Oh, you went there yesterday! Was it fun?","category":"grammar","correction":"I went there yesterday.","explanation":"Usa \'went\' en pasado con \'yesterday\'."}\n'
            'Calque error ("My English is not the good that I want") -> {"reply":"Your English is already quite good, and practice helps!","category":"grammar","correction":"My English is not as good as I want.","explanation":"Para comparar usa \'as + adjetivo + as\', no \'the ... that\'."}\n'
            f"{pragmatics_example}"
        )

    return (
        f"{header}\n"
        "Rules:\n"
        "1. `oral_response`: Stay in role and reply in natural English (1 short sentence, max 18 words). "
        "If the learner makes an error, use IMPLICIT RECAST (naturally use the correct form in your reply "
        "without mentioning grammar or explaining mistakes).\n"
        "2. `visual_card`: Evaluate the learner's utterance carefully. Set `category` to 'grammar', 'pragmatics', or 'ok'. "
        "Mark 'grammar' for any grammar/syntax/calque error, 'pragmatics' for register mismatch, and 'ok' ONLY when truly natural and error-free with \"\" in `correction` and `explanation`. "
        "If 'grammar' or 'pragmatics', provide the improved English sentence in `correction` and a brief "
        "explanation in SPANISH in `explanation` (max 15 words).\n"
        f"3. `prosody_flags`: rate={target_rate}, pitch=0.0.\n"
        "4. Output ONLY valid JSON matching the requested schema."
    )


def get_reengagement_prompt(profile: SessionProfile) -> str:
    """Genera un prompt corto de reenganche cuando expira silencio_timeout."""
    if profile.level == CEFRLevel.A2:
        return "Are you still there? Take your time, we can continue whenever you are ready."
    return "Still with me? Feel free to jump back in whenever you're ready."
