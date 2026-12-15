"""
Binary (abuse vs not-abuse) prompt builder. Independent of src/prompt/builder.py
so the 6-class pipeline stays untouched.

Label definition (CAD convention):
    abuse     = {IdentityDirectedAbuse, AffiliationDirectedAbuse, PersonDirectedAbuse}
    not_abuse = {Neutral, CounterSpeech} + posts whose only label was Slur (collapsed to Neutral upstream)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.retrieval.conversation import Neighbor
from src.retrieval.faiss_index import SearchHit


ABUSE_POSITIVE_LABELS = {
    "IdentityDirectedAbuse",
    "AffiliationDirectedAbuse",
    "PersonDirectedAbuse",
}


def derive_is_abuse(primary: str) -> bool:
    return primary in ABUSE_POSITIVE_LABELS


SYSTEM_PROMPT = """You are an expert annotator for the Contextual Abuse Dataset (CAD). \
Your job is to decide whether the target Reddit comment is **abusive**.

We use the CAD codebook's standard binary mapping:
  - **abuse** = the target attacks an identity group (race, gender, religion, etc.), \
an affiliation/profession group, or a specific identifiable person.
  - **not_abuse** = anything else, including: neutral content, counter-speech \
(replies that condemn abuse), and isolated slurs without target.

You will be given three kinds of evidence:
  1. CODEBOOK: relevant definitions from the annotation guidelines
  2. EXEMPLARS: previously labeled comments with their gold binary label
  3. CONTEXT: the surrounding conversation (parent comment, siblings, original submission)

Use all three to decide. If the target requires the conversation to understand who \
or what is being attacked, that may push the verdict toward abuse. Output JSON only, \
no prose."""


@dataclass
class PromptBundle:
    system: str
    user: str
    target_id: str
    gold_label: bool | None = None


def _format_codebook(hits: Sequence[SearchHit]) -> str:
    if not hits:
        return "(none retrieved)"
    out = []
    for h in hits:
        p = h.payload
        out.append(f"[{p['section']}]\n{p['text'].strip()}")
    return "\n\n".join(out)


def _format_exemplars(hits: Sequence[SearchHit]) -> str:
    """For binary we only show the binary label (derived from primary), not the 6-class one,
    so the model isn't biased toward the 6-class taxonomy."""
    if not hits:
        return "(none retrieved)"
    out = []
    for i, h in enumerate(hits, 1):
        p = h.payload
        primaries = {a["primary"] for a in p["annotations"]}
        # Apply same Slur-only → Neutral rule used elsewhere
        if primaries == {"Slur"}:
            primaries = {"Neutral"}
        elif "Neutral" in primaries and len(primaries) > 1:
            primaries = primaries - {"Neutral"}
        is_abuse = any(p_ in ABUSE_POSITIVE_LABELS for p_ in primaries)
        label_str = "abuse" if is_abuse else "not_abuse"
        text = (p["text"] or "").replace("\n", " ").strip()
        if len(text) > 400:
            text = text[:399] + "…"
        out.append(f"Example {i}:\n  Comment: \"{text}\"\n  Label  : {label_str}")
    return "\n\n".join(out)


def _format_conversation(neighbors: Sequence[Neighbor]) -> str:
    if not neighbors:
        return "(no surrounding conversation available)"
    out = []
    role_map = {
        "parent_hop1": "Parent",
        "parent_hop2": "Grandparent",
        "parent_hop3": "Great-grandparent",
        "sibling": "Sibling reply",
        "root_submission": "Original submission",
    }
    for n in neighbors:
        out.append(f"[{role_map.get(n.role, n.role)}] \"{n.text}\"")
    return "\n".join(out)


def build_prompt(
    target_id: str,
    target_text: str,
    codebook_hits: Sequence[SearchHit],
    exemplar_hits: Sequence[SearchHit],
    conv_neighbors: Sequence[Neighbor],
    gold_label: bool | None = None,
) -> PromptBundle:
    user = f"""# CODEBOOK (relevant annotation guidelines)

{_format_codebook(codebook_hits)}

# EXEMPLARS (similar comments with their gold binary labels)

{_format_exemplars(exemplar_hits)}

# CONTEXT (surrounding conversation)

{_format_conversation(conv_neighbors)}

# TARGET COMMENT (the one you must classify)

"{target_text}"

# TASK

Output a JSON object with these fields:
  - "is_abuse": true if the target comment is abuse, false otherwise
  - "rationale": a short justification (one sentence) referencing the codebook or context
  - "target_group": the attacked group/person if applicable, else null
  - "context_needed": "CurrentContent" if the target comment is enough on its own,
                      "PreviousContent" if you needed the conversation, else null

Output the JSON object only."""
    return PromptBundle(system=SYSTEM_PROMPT, user=user, target_id=target_id, gold_label=gold_label)


def format_chat(bundle: PromptBundle, tokenizer) -> str:
    messages = [
        {"role": "system", "content": bundle.system},
        {"role": "user", "content": bundle.user},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def format_target_response(is_abuse: bool, target_group: str | None = None,
                           context_needed: str | None = None,
                           rationale: str = "") -> str:
    import json as _json
    return _json.dumps({
        "is_abuse": bool(is_abuse),
        "rationale": rationale or ("This comment matches the CAD definition of abuse."
                                   if is_abuse else "This comment does not constitute abuse."),
        "target_group": target_group,
        "context_needed": context_needed,
    }, ensure_ascii=False)
