"""Orquestador cognitivo: memoria deslizante, llamada LLM y degradación elegante."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
import difflib
import json
import logging
import os
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from src.config import LEVEL_PARAMS, Settings
from src.core.prompts import build_system_prompt
from src.core.schemas import (
    CorrectionCategory,
    ProsodyFlags,
    SessionProfile,
    TutorResponse,
    VisualCard,
)

logger = logging.getLogger(__name__)

CONTINGENCY_ORAL_RESPONSE = "Sorry, I didn't quite catch that, could you say it again?"
SUPPORTED_PROVIDERS = {"ollama", "openai", "gemini", "mock"}


class _OllamaCompactOutput(BaseModel):
    """Esquema plano para Ollama: corrige al alumno antes de generar `reply` para evitar mezclas."""

    category: CorrectionCategory
    correction: str = Field(...)
    explanation: str = Field(...)
    reply: str = Field(..., min_length=1)


_OLLAMA_RESPONSE_SCHEMA: dict[str, Any] = _OllamaCompactOutput.model_json_schema()


def _extract_complete_json_string_field(buffer: str, field_name: str) -> str | None:
    """Extrae el valor de un campo string JSON ya cerrado dentro de un buffer parcial."""
    match = re.search(rf'"{re.escape(field_name)}"\s*:\s*"', buffer)
    if match is None:
        return None
    start_quote = match.end() - 1
    idx = match.end()
    escaped = False
    while idx < len(buffer):
        ch = buffer[idx]
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            raw_literal = buffer[start_quote : idx + 1]
            try:
                decoded = json.loads(raw_literal)
                return decoded if isinstance(decoded, str) else None
            except json.JSONDecodeError:
                return None
        idx += 1
    return None


class CognitiveOrchestrator:
    """Coordina historial conversacional, validación Pydantic y fallbacks."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self._provider = self.settings.llm_provider.lower().strip()
        if self._provider not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Proveedor LLM no soportado: {self._provider}")

        self._client: Any = None
        # Cada turno consta de 2 mensajes (user + assistant)
        self._history: deque[dict[str, str]] = deque(
            maxlen=self.settings.max_history_turns * 2
        )

    def process_turn(
        self,
        transcript: str,
        profile: SessionProfile,
        on_oral_ready: Callable[[str, float], None] | None = None,
    ) -> TutorResponse:
        """Procesa un turno del usuario y devuelve una respuesta validada."""
        clean_transcript = transcript.strip()
        if not clean_transcript:
            return self._build_contingency_response(transcript, profile)

        messages = self._build_messages(clean_transcript, profile)

        # Hasta 2 intentos (llamada inicial + 1 reintento en caso de fallo completo)
        for attempt in range(1, 3):
            try:
                raw_output = (
                    self._call_llm(messages, profile, on_oral_ready=on_oral_ready)
                    if on_oral_ready is not None
                    else self._call_llm(messages, profile)
                )
                response = self._parse_with_degradation(
                    raw_output, clean_transcript, profile
                )
                self._history.append({"role": "user", "content": clean_transcript})
                self._history.append(
                    {"role": "assistant", "content": response.oral_response}
                )
                return response
            except Exception as exc:
                logger.warning("Intento %d fallido en CognitiveOrchestrator: %s", attempt, exc)

        return self._build_contingency_response(clean_transcript, profile)

    def reset_history(self) -> None:
        """Limpia el buffer de memoria conversacional."""
        self._history.clear()

    def load_history(self, turns: list[tuple[str, str]]) -> None:
        """Carga en la ventana deslizante una lista de turnos `(usuario, tutor)`."""
        self._history.clear()
        for user_text, tutor_text in turns:
            clean_user = user_text.strip()
            clean_tutor = tutor_text.strip()
            if clean_user:
                self._history.append({"role": "user", "content": clean_user})
            if clean_tutor:
                self._history.append({"role": "assistant", "content": clean_tutor})

    def warmup(self, profile: SessionProfile | None = None) -> None:
        """Pre-carga el modelo LLM local y compila la gramática JSON antes del primer turno."""
        if self._provider == "mock":
            return
        if self._provider == "ollama":
            sample_profile = profile or SessionProfile()
            messages = self._build_messages("Hello.", sample_profile)
            try:
                self._get_client().chat(
                    model=self.settings.ollama_model,
                    messages=messages,
                    format=_OLLAMA_RESPONSE_SCHEMA,
                    keep_alive="15m",
                    options={
                        "num_ctx": 1024,
                        "num_predict": 32,
                        "temperature": 0.1,
                        "repeat_penalty": 1.15,
                    },
                )
            except Exception as exc:
                logger.warning("Warmup de Ollama omitido: %s", exc)

    def _get_client(self) -> Any:
        """Inicializa y reutiliza el cliente del proveedor LLM configurado."""
        if self._client is not None:
            return self._client

        if self._provider == "ollama":
            import ollama

            self._client = ollama.Client(host=self.settings.ollama_base_url)
        elif self._provider == "openai":
            from openai import OpenAI

            self._client = OpenAI(api_key=self.settings.openai_api_key)
        elif self._provider == "gemini":
            from google import genai

            self._client = genai.Client(api_key=self.settings.gemini_api_key)

        return self._client

    def _build_messages(
        self, transcript: str, profile: SessionProfile
    ) -> list[dict[str, str]]:
        """Construye la lista de mensajes con el System Prompt y la ventana deslizante."""
        return [
            {
                "role": "system",
                "content": build_system_prompt(
                    profile, compact_schema=(self._provider == "ollama")
                ),
            },
            *list(self._history),
            {"role": "user", "content": transcript},
        ]

    def _call_llm(
        self,
        messages: list[dict[str, str]],
        profile: SessionProfile,
        on_oral_ready: Callable[[str, float], None] | None = None,
    ) -> str:
        """Invoca al proveedor LLM configurado exigiendo salida JSON (con streaming en Ollama si hay callback)."""
        if self._provider == "ollama":
            ollama_options = {
                "num_ctx": 1024,
                "num_predict": 140,
                "temperature": 0.1,
                "repeat_penalty": 1.15,
            }
            if on_oral_ready is not None:
                stream = self._get_client().chat(
                    model=self.settings.ollama_model,
                    messages=messages,
                    format=_OLLAMA_RESPONSE_SCHEMA,
                    keep_alive="15m",
                    stream=True,
                    options=ollama_options,
                )
                parts: list[str] = []
                fired = False
                default_rate = self._default_rate(profile)
                for chunk in stream:
                    piece = (
                        chunk.get("message", {}).get("content", "")
                        if isinstance(chunk, dict)
                        else getattr(getattr(chunk, "message", None), "content", "")
                    )
                    if piece:
                        parts.append(str(piece))
                        if not fired:
                            accumulated = "".join(parts)
                            oral_text = _extract_complete_json_string_field(
                                accumulated, "reply"
                            ) or _extract_complete_json_string_field(
                                accumulated, "oral_response"
                            )
                            if oral_text and oral_text.strip():
                                fired = True
                                try:
                                    on_oral_ready(oral_text.strip(), default_rate)
                                except Exception as cb_exc:
                                    logger.debug("Callback on_oral_ready omitido: %s", cb_exc)
                return "".join(parts)

            res = self._get_client().chat(
                model=self.settings.ollama_model,
                messages=messages,
                format=_OLLAMA_RESPONSE_SCHEMA,
                keep_alive="15m",
                options=ollama_options,
            )
            return res["message"]["content"]

        if self._provider == "openai":
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            res = self._get_client().chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                response_format={"type": "json_object"},
            )
            return res.choices[0].message.content or ""

        if self._provider == "gemini":
            from google.genai import types

            model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            system_instruction = messages[0]["content"]
            contents = [
                f"{m['role'].upper()}: {m['content']}" for m in messages[1:]
            ]
            res = self._get_client().models.generate_content(
                model=model,
                contents="\n".join(contents),
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=TutorResponse,
                ),
            )
            return res.text or ""

        default_rate = self._default_rate(profile)
        return json.dumps(
            {
                "transcript": messages[-1]["content"],
                "oral_response": "That sounds great! Could you tell me a bit more?",
                "visual_card": {
                    "correction": "",
                    "category": "ok",
                    "explanation": "",
                },
                "prosody_flags": {"rate": default_rate, "pitch": 0.0},
            }
        )

    @staticmethod
    def _clean_json(raw_output: str) -> str:
        """Elimina bloques Markdown o texto envolvente alrededor del objeto JSON."""
        text = raw_output.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        if not text.startswith("{"):
            start = text.find("{")
            end = text.rfind("}")
            if 0 <= start < end:
                text = text[start : end + 1].strip()
        return text

    @staticmethod
    def _default_rate(profile: SessionProfile) -> float:
        """Obtiene la velocidad de habla por defecto según el nivel MCER."""
        return LEVEL_PARAMS.get(profile.level.value, {}).get("speech_rate", 1.0)

    @staticmethod
    def _normalize_for_compare(text: str) -> str:
        cleaned = re.sub(r"[^\w\s]", "", text.lower())
        return re.sub(r"\s+", " ", cleaned).strip()

    @classmethod
    def _text_similarity(cls, a: str, b: str) -> float:
        na = cls._normalize_for_compare(a)
        nb = cls._normalize_for_compare(b)
        if not na or not nb:
            return 0.0
        return difflib.SequenceMatcher(None, na, nb).ratio()

    @staticmethod
    def _looks_like_spanish_explanation(text: str) -> bool:
        lower = text.strip().lower()
        if not lower:
            return False
        prefixes = (
            "usa ",
            "evita ",
            "se dice ",
            "se usa ",
            "en lugar de",
            "el error",
            "falta ",
            "debes ",
        )
        return lower.startswith(prefixes) or " en lugar de " in lower or " en vez de " in lower

    @classmethod
    def _looks_like_tutor_answer(cls, correction: str, transcript: str) -> bool:
        corr_low = correction.strip().lower()
        user_low = transcript.strip().lower()
        if not corr_low:
            return False
        tutor_prefixes = (
            "i can give you",
            "i can make you",
            "i can help you",
            "of course,",
            "sure,",
            "certainly,",
            "actually,",
            "i'm not really sure",
        )
        if corr_low.startswith(tutor_prefixes) and not user_low.startswith(tutor_prefixes):
            return True
        if user_low.startswith("i ") and corr_low.startswith("you "):
            return True
        if transcript.strip().endswith("?") and "?" not in correction:
            if cls._text_similarity(correction, transcript) < 0.35:
                return True
        return False

    @classmethod
    def _word_overlap_ratio(cls, transcript: str, correction: str) -> float:
        user_words = set(cls._normalize_for_compare(transcript).split())
        corr_words = set(cls._normalize_for_compare(correction).split())
        if not user_words:
            return 0.0
        return len(user_words & corr_words) / len(user_words)

    _TRIVIAL_VALID_PHRASES: frozenset[str] = frozenset(
        {
            "hello",
            "hi",
            "hello how are you",
            "hi how are you",
            "i said hello how are you",
            "how are you",
            "how are you doing",
            "good morning",
            "good afternoon",
            "good evening",
            "thank you",
            "thanks",
            "thanks a lot",
            "you are welcome",
            "yes",
            "no",
            "okay",
            "ok",
        }
    )

    _NOOP_PAIR_PATTERN = re.compile(
        r"""['"“]([^'"”]+)['"”]\s+(?:en lugar de|en vez de|instead of|por|a)\s+['"“]([^'"”]+)['"”]""",
        flags=re.IGNORECASE,
    )

    @classmethod
    def _has_noop_replacement(cls, text: str) -> bool:
        for match in cls._NOOP_PAIR_PATTERN.finditer(text):
            left = cls._normalize_for_compare(match.group(1))
            right = cls._normalize_for_compare(match.group(2))
            if left and left == right:
                return True
        return False

    @classmethod
    def _detect_classic_l2_grammar(cls, transcript: str) -> VisualCard | None:
        """Red de seguridad determinista para calcos L2 español->inglés inequívocos."""
        text = transcript.strip()
        if not text:
            return None

        rules: list[tuple[re.Pattern[str], Any, str]] = [
            (
                re.compile(r"\bI have (\d+|eighteen|nineteen|twenty|thirty|forty|fifty|\w+) years(?:\s+old)?\b", re.IGNORECASE),
                r"I am \1 years old",
                "En inglés la edad se expresa con 'to be' ('I am ... years old'), no con 'have'.",
            ),
            (
                re.compile(r"\b(he|she|it)\s+don't\b", re.IGNORECASE),
                lambda m: f"{m.group(1)} doesn't",
                "En tercera persona singular ('he/she/it') se usa 'doesn't', no 'don't'.",
            ),
            (
                re.compile(r"\bin home\b", re.IGNORECASE),
                "at home",
                "En inglés se dice 'at home', no 'in home'.",
            ),
            (
                re.compile(r"\b(?:I am|I'm)\s+agree\b", re.IGNORECASE),
                "I agree",
                "'Agree' es un verbo: se dice 'I agree', sin el verbo 'to be'.",
            ),
            (
                re.compile(r"\bpeople is\b", re.IGNORECASE),
                "people are",
                "'People' es plural en inglés: concuerda con 'are', no con 'is'.",
            ),
            (
                re.compile(r"\bdepend(s)? of\b", re.IGNORECASE),
                lambda m: f"depend{m.group(1) or ''} on",
                "En inglés se dice 'depend on', no 'depend of'.",
            ),
            (
                re.compile(r"\bmarried with\b", re.IGNORECASE),
                "married to",
                "En inglés se dice 'married to', no 'married with'.",
            ),
            (
                re.compile(r"\b(I|you|we|they)\s+no\s+(eat|go|like|want|have|know|speak|understand|work|study)\b", re.IGNORECASE),
                lambda m: f"{m.group(1)} don't {m.group(2)}",
                "Para negar verbos en inglés usa 'don't' o 'didn't', no solo 'no'.",
            ),
        ]
        irregular_past = {
            "buyed": "bought",
            "goed": "went",
            "eated": "ate",
            "taked": "took",
            "maked": "made",
            "writed": "wrote",
            "speaked": "spoke",
        }
        past_pattern = re.compile(r"\b(" + "|".join(irregular_past) + r")\b", re.IGNORECASE)
        if past_pattern.search(text):
            fixed = past_pattern.sub(lambda m: irregular_past[m.group(1).lower()], text)
            if cls._normalize_for_compare(fixed) != cls._normalize_for_compare(text):
                return VisualCard(
                    correction=fixed,
                    category=CorrectionCategory.GRAMMAR,
                    explanation="Usa la forma irregular del pasado en lugar de añadir '-ed'.",
                )

        for pattern, repl, explanation in rules:
            if pattern.search(text):
                fixed = pattern.sub(repl, text)
                if cls._normalize_for_compare(fixed) != cls._normalize_for_compare(text):
                    return VisualCard(
                        correction=fixed,
                        category=CorrectionCategory.GRAMMAR,
                        explanation=explanation,
                    )
        return None

    @classmethod
    def _sanitize_explanation(
        cls,
        explanation: str,
        transcript: str,
        category: CorrectionCategory,
    ) -> str:
        cleaned = re.sub(r"\s+", " ", explanation).strip(" ,;")
        if cleaned and cleaned[-1] not in ".!?":
            cleaned = f"{cleaned}."

        transcript_norm = cls._normalize_for_compare(transcript)
        transcript_tokens = set(transcript_norm.split())
        citation_pattern = re.compile(
            r"""(?:en lugar de|en vez de|instead of|más natural que|\bno)\s+['"“]([^'"”]+)['"”]""",
            flags=re.IGNORECASE,
        )

        kept_sentences: list[str] = []
        removed_any = False
        removed_noop = False
        for sent in re.split(r"(?<=[.!?])\s+", cleaned) if cleaned else []:
            sent = sent.strip()
            if not sent:
                continue
            is_noop = cls._has_noop_replacement(sent)
            hallucinated = is_noop
            if not hallucinated:
                for match in citation_pattern.finditer(sent):
                    cited_norm = cls._normalize_for_compare(match.group(1))
                    if not cited_norm:
                        continue
                    cited_words = cited_norm.split()
                    if len(cited_words) == 1:
                        if cited_words[0] not in transcript_tokens:
                            hallucinated = True
                            break
                    elif cited_norm not in transcript_norm:
                        hallucinated = True
                        break
            if hallucinated:
                removed_any = True
                if is_noop:
                    removed_noop = True
            else:
                kept_sentences.append(sent)

        result = " ".join(kept_sentences).strip()
        if result:
            return result
        if removed_noop and category == CorrectionCategory.GRAMMAR:
            return ""
        if removed_any or not cleaned:
            if category == CorrectionCategory.PRAGMATICS:
                return "En este registro resulta más adecuada y natural la formulación sugerida."
            return "Revisa la estructura sugerida para que la frase sea correcta y natural en inglés."
        return cleaned

    def _parse_with_degradation(
        self, raw_output: str, transcript: str, profile: SessionProfile
    ) -> TutorResponse:
        """Valida la salida JSON preservando oral_response si falla visual_card."""
        data: dict[str, Any] = json.loads(self._clean_json(raw_output))
        if not isinstance(data, dict):
            raise ValueError("El JSON devuelto no es un objeto.")

        oral = data.get("oral_response") or data.get("reply")
        if not isinstance(oral, str) or not oral.strip():
            raise ValueError("oral_response ausente o vacío.")

        card_validation_failed = False
        try:
            if isinstance(data.get("visual_card"), dict):
                visual_card = VisualCard.model_validate(data["visual_card"])
            elif "category" in data:
                visual_card = VisualCard.model_validate(
                    {
                        "category": data.get("category") or CorrectionCategory.OK.value,
                        "correction": data.get("correction") or "",
                        "explanation": data.get("explanation") or "",
                    }
                )
            else:
                visual_card = VisualCard()
        except ValidationError:
            visual_card = VisualCard()
            card_validation_failed = True

        # Evita falsos errores, fugas de `oral_response` en `correction` o explicaciones alucinadas.
        if visual_card.category == CorrectionCategory.OK:
            visual_card = VisualCard()
        else:
            corr_clean = re.sub(r"\s+", " ", visual_card.correction).strip(" ,")
            exp_clean = re.sub(r"\s+", " ", visual_card.explanation).strip(" ,;")
            user_norm = self._normalize_for_compare(transcript)

            if self._looks_like_spanish_explanation(corr_clean):
                if not exp_clean:
                    exp_clean = corr_clean
                corr_clean = ""

            if not corr_clean:
                visual_card = VisualCard()
            elif self._normalize_for_compare(corr_clean) == user_norm:
                visual_card = VisualCard()
            elif visual_card.category == CorrectionCategory.GRAMMAR and (
                user_norm in self._TRIVIAL_VALID_PHRASES
                or (
                    len(user_norm.split()) >= 4
                    and self._word_overlap_ratio(transcript, corr_clean) < 0.35
                )
            ):
                visual_card = VisualCard()
            elif (
                (
                    self._text_similarity(corr_clean, oral) >= 0.72
                    and self._text_similarity(corr_clean, transcript) < 0.45
                )
                or self._looks_like_tutor_answer(corr_clean, transcript)
            ):
                visual_card = VisualCard()
            else:
                sanitized_exp = self._sanitize_explanation(
                    exp_clean, transcript, visual_card.category
                )
                if not sanitized_exp:
                    visual_card = VisualCard()
                else:
                    visual_card = VisualCard(
                        correction=corr_clean,
                        category=visual_card.category,
                        explanation=sanitized_exp,
                    )

        if not card_validation_failed and visual_card.category == CorrectionCategory.OK:
            l2_card = self._detect_classic_l2_grammar(transcript)
            if l2_card is not None:
                visual_card = l2_card

        default_rate = self._default_rate(profile)
        try:
            prosody_flags = ProsodyFlags.model_validate(
                data.get("prosody_flags") or {"rate": default_rate, "pitch": 0.0}
            )
        except ValidationError:
            prosody_flags = ProsodyFlags(rate=default_rate, pitch=0.0)

        return TutorResponse(
            transcript=transcript,
            oral_response=oral.strip(),
            visual_card=visual_card,
            prosody_flags=prosody_flags,
        )

    def _build_contingency_response(
        self, transcript: str, profile: SessionProfile
    ) -> TutorResponse:
        """Construye una respuesta acústica de contingencia cuando falla todo tras reintento."""
        return TutorResponse(
            transcript=transcript,
            oral_response=CONTINGENCY_ORAL_RESPONSE,
            visual_card=VisualCard(),
            prosody_flags=ProsodyFlags(rate=self._default_rate(profile), pitch=0.0),
        )