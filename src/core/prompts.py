"""Plantillas de System Prompt parametrizadas por nivel MCER y registro social."""

from __future__ import annotations

from src.config import LEVEL_PARAMS
from src.core.schemas import CEFRLevel, SessionProfile, SocialRegister

LEVEL_INSTRUCTIONS: dict[CEFRLevel, str] = {
    CEFRLevel.A2: (
        "Level A2 (Basic): Keep your oral reply simple and short using everyday vocabulary. "
        "Still flag clear grammar, tense, preposition, word-order, or calque errors in feedback."
    ),
    CEFRLevel.B2_C1: (
        "Level B2/C1 (Advanced): Use natural connected speech, idioms, and rich vocabulary. "
        "Flag grammar errors, wrong prepositions, broken or incoherent phrasing, literal calques, "
        "collocation mistakes, or inappropriate register."
    ),
}

REGISTER_INSTRUCTIONS: dict[SocialRegister, str] = {
    SocialRegister.FORMAL: (
        "Formal register: Require polite, professional phrasing ('Could you please...', 'I would like to...'). "
        "Flag blunt imperatives ('Give me...', 'Send me...') AND overly casual fillers/slang "
        "('guy', 'dude', 'it's okay' as closing) as 'pragmatics'."
    ),
    SocialRegister.INFORMAL: (
        "Informal register: Favor contractions, natural idioms, and casual flow. "
        "Flag overly stiff phrasing as 'pragmatics'."
    ),
    SocialRegister.EVERYDAY: (
        "Everyday register: Keep a warm, natural tone suited to daily conversation; "
        "flag rude phrasing or unnatural calques."
    ),
}

_PRAGMATICS_EXAMPLES: dict[SocialRegister, str] = {
    SocialRegister.FORMAL: (
        'User: "Give me the contract right now."\n'
        '{"category":"pragmatics","reply":"Certainly, I will send it over shortly.",'
        '"correction":"Could you please send me the contract?",'
        '"explanation":"En registro formal evita imperativos bruscos; usa \'Could you please...\'."}'
    ),
    SocialRegister.INFORMAL: (
        'User: "I would be most obliged to request water."\n'
        '{"category":"pragmatics","reply":"Sure, here is some water!",'
        '"correction":"Could I grab some water?",'
        '"explanation":"En registro informal suena demasiado rígido; usa expresiones cotidianas."}'
    ),
    SocialRegister.EVERYDAY: (
        'User: "Give me the menu now."\n'
        '{"category":"pragmatics","reply":"Sure, here is the menu for you.",'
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
            'Respond ONLY with JSON: {"category","reply","correction","explanation"}.\n'
            "- `category`: 'grammar' (tense, preposition, article, calque, or broken/incoherent syntax), 'pragmatics' (wrong tone or register), or 'ok' (ONLY if 100% accurate and natural).\n"
            "- `reply`: 1 short in-role English sentence (max 14 words) using IMPLICIT RECAST.\n"
            "- `correction`: when category is 'grammar' or 'pragmatics', ALWAYS write the complete corrected English sentence keeping 'I'/'my'.\n"
            "- `explanation`: when category is 'grammar' or 'pragmatics', ALWAYS explain why in concise SPANISH (max 14 words).\n"
            "Examples:\n"
            'User: "I would like a coffee, please."\n'
            '{"category":"ok","reply":"Coming right up! Anything else?","correction":"","explanation":""}\n'
            'User: "Good morning, I would like to discuss my experience."\n'
            '{"category":"ok","reply":"Good morning! Please tell me about your recent roles.","correction":"","explanation":""}\n'
            'User: "I go there yesterday."\n'
            '{"category":"grammar","reply":"Oh, you went there yesterday! Was it good?","correction":"I went there yesterday.","explanation":"Usa \'went\' en pasado con \'yesterday\'."}\n'
            'User: "My English is not the good that I want."\n'
            '{"category":"grammar","reply":"Your English is already quite good!","correction":"My English is not as good as I want.","explanation":"Usa \'as + adjetivo + as\', no \'the ... that\'."}\n'
            'User: "Hey dude, I want to talk with you with some problems they have. It\'s okay."\n'
            '{"category":"grammar","reply":"I would be happy to discuss those global issues with you.","correction":"I would like to talk to you about some current problems. Is that alright?","explanation":"Usa \'talk to you about\' en lugar de \'talk with you with\' y evita el tono informal."}\n'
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
