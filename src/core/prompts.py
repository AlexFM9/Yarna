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
        '{"category":"pragmatics","correction":"Could you please send me the contract?",'
        '"explanation":"En registro formal evita imperativos bruscos; usa \'Could you please...\'",'
        '"reply":"Certainly, I will send the contract over shortly."}'
    ),
    SocialRegister.INFORMAL: (
        'User: "I would be most obliged to request water."\n'
        '{"category":"pragmatics","correction":"Could I grab some water?",'
        '"explanation":"En registro informal suena demasiado rígido; usa una forma cotidiana.",'
        '"reply":"Sure, here is some water!"}'
    ),
    SocialRegister.EVERYDAY: (
        'User: "Give me the menu now."\n'
        '{"category":"pragmatics","correction":"Could I see the menu, please?",'
        '"explanation":"Resulta demasiado brusco; suaviza la petición con \'please\'.",'
        '"reply":"Of course, here is the menu for you."}'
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
            'Output ONLY single-line JSON: {"category","correction","explanation","reply"}.\n'
            "RULES:\n"
            "1. `category`: evaluate ONLY the USER's message. Use 'ok' whenever the USER's English is grammatically valid and appropriate (do NOT invent nitpicks or alter valid 'please'/'team structure'). NEVER flag capitalization or punctuation (input is spoken speech). NEVER paraphrase valid short greetings or phrases (e.g. 'Hello, how are you?', 'I said hello, how are you?'). Use 'grammar' ONLY for real grammar/verb/preposition/calque/syntax mistakes; 'pragmatics' ONLY for clear tone/register mismatch.\n"
            "2. `correction`: if category!='ok', rewrite ONLY the USER's sentence/question in natural English keeping the USER's subject, meaning, and '?' if it is a question (NEVER write your answer here). If 'ok', write \"\".\n"
            "3. `explanation`: if category!='ok', brief reason in SPANISH (max 15 words) citing ONLY words the USER actually wrote. If 'ok', write \"\".\n"
            "4. `reply`: 1 short in-role English reply (max 14 words) answering the USER using IMPLICIT RECAST.\n"
            "Examples:\n"
            'User: "How are you today? What did you do this morning?"\n'
            '{"category":"ok","correction":"","explanation":"","reply":"I am great, thanks! I went for a walk this morning."}\n'
            'User: "I would like a coffee with milk, please."\n'
            '{"category":"ok","correction":"","explanation":"","reply":"One coffee with milk coming right up! Anything else?"}\n'
            'User: "Could you tell me more about your team?"\n'
            '{"category":"ok","correction":"","explanation":"","reply":"Sure, we are a small team of six engineers."}\n'
            'User: "What is your daily job when you are in home?"\n'
            '{"category":"grammar","correction":"What is your daily routine when you are at home?","explanation":"Se dice \'at home\' (no \'in home\') y \'daily routine\' para la rutina diaria.","reply":"At home my daily routine is cooking and reading. What about yours?"}\n'
            'User: "Yesterday I go to the store and buyed milk."\n'
            '{"category":"grammar","correction":"Yesterday I went to the store and bought milk.","explanation":"En pasado usa los verbos irregulares \'went\' y \'bought\'.","reply":"Oh, you went to the store and bought milk! Did you get anything else?"}\n'
            'User: "My English is not the fluent that I wish."\n'
            '{"category":"grammar","correction":"My English is not as fluent as I would like.","explanation":"Usa \'as + adjetivo + as\', no \'the ... that\'.","reply":"Your English is already quite fluent, and practicing helps a lot!"}\n'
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
