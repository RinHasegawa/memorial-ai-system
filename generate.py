"""Single-turn production dispatch with an isolated synthetic runtime."""
import hashlib
from dataclasses import dataclass
from types import SimpleNamespace

from groq import APIStatusError, GroqError
from src import llm
from src.research_response import prepare_persona_turn, prepare_retrieval_turn

MODEL = "openai/gpt-oss-120b"


class GenerationFailure(RuntimeError):
    """A failed trial must not be scored as a response."""


@dataclass
class GeneratedResponse:
    text: str
    source_ids: list[str]
    reference: dict


def sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def production(conn, facts, persona, corpus, dense, api_key):
    if not api_key or dense.corpus_digest != corpus.digest:
        raise ValueError("Check the API key and corpus version.")
    settings = SimpleNamespace(groq_api_key=api_key, groq_model=MODEL, retrieval_top_k=5)

    class ProductionGenerator:
        def generate(self, method, user_message):
            if method == "B":
                turn = prepare_persona_turn(
                    conn, user_message, facts, persona, settings.groq_api_key, settings.groq_model,
                )
                reference = turn.memory_reference
                if reference.status in ("routing_error", "matching_error", "catalog_error", "invalid_candidate"):
                    raise GenerationFailure(reference.status)
                details = {
                    "memory_status": reference.status,
                    "memory_id": reference.memory.memory_id if reference.memory else None,
                }
            else:
                turn = prepare_retrieval_turn(
                    user_message, facts, corpus, settings.retrieval_top_k,
                    dense_retriever=dense if method == "C" else None,
                )
                details = {"retrieval_scores": turn.dense_result.scores} if turn.dense_result else {}
            details["user_prompt_sha256"] = sha256(turn.prompt)
            try:
                text = llm.generate_with_groq(
                    settings.groq_api_key, settings.groq_model, turn.prompt, max_retries=0,
                )
            except APIStatusError as exc:
                raise GenerationFailure(f"api_http_{exc.status_code}") from None
            except GroqError as exc:
                raise GenerationFailure(type(exc).__name__) from None
            return GeneratedResponse(text, turn.source_ids, details)

    return ProductionGenerator()
