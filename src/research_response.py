"""Shared single-turn reference and user-role assembly for the research apps."""

from dataclasses import dataclass

from src.evaluation_corpus import keyword_examples
from src.persona_memories import prepare_memory_reference
from src.prompting import build_prepared_prompt, build_prompt


@dataclass(frozen=True)
class PreparedTurn:
    prompt: str
    source_ids: list[str]
    examples: list[dict]
    dense_result: object = None
    memory_reference: object = None


def prepare_retrieval_turn(user_message, facts, corpus, top_k, *, dense_retriever=None):
    dense_result = None
    if dense_retriever is None:
        examples = keyword_examples(corpus, user_message, top_k)
    else:
        dense_result = dense_retriever.search(corpus, user_message, limit=top_k)
        examples = dense_result.examples
    return PreparedTurn(
        build_prompt(user_message, examples, facts),
        [row["source_id"] for row in examples],
        examples,
        dense_result=dense_result,
    )


def prepare_persona_turn(conn, user_message, facts, persona, api_key, model):
    reference = prepare_memory_reference(conn, user_message, api_key, model)
    memory = reference.memory
    prompt = build_prepared_prompt(
        user_message, facts, persona.instructions,
        memory_summary=memory.summary if memory else None,
        memory_unconfirmed=reference.status not in ("normal", "used", "not_checked"),
    )
    return PreparedTurn(
        prompt, list(memory.source_ids) if memory else [], [], memory_reference=reference,
    )
