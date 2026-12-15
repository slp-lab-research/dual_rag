"""
Prompt builder: combines retrieved codebook chunks, exemplars, and conversation
context into a single classification prompt. Returns a (system, user) tuple
compatible with chat-formatted LLMs (Llama-3 Instruct, Qwen-Instruct, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.retrieval.conversation import Neighbor
from src.retrieval.faiss_index import SearchHit


PRIMARY_LABELS = [
    "Neutral",
    "IdentityDirectedAbuse",
    "AffiliationDirectedAbuse",
    "PersonDirectedAbuse",
    "CounterSpeech",
]  # 5-class: Slur is folded into Neutral per CAD convention

ABUSE_POSITIVE_LABELS = {
    "IdentityDirectedAbuse",
    "AffiliationDirectedAbuse",
    "PersonDirectedAbuse",
}


def derive_is_abuse(primary: str) -> bool:
    """Binary mapping consistent with src.data.load_cad.ABUSE_POSITIVE_LABELS."""
    return primary in ABUSE_POSITIVE_LABELS


SYSTEM_PROMPT = """You are an expert annotator for the Contextual Abuse Dataset (CAD). \
Your job is to classify a target Reddit comment into exactly one of the five primary \
categories defined in the CAD codebook:

  - Neutral: not abusive (this also covers standalone slurs without other abuse signal, \
per the CAD convention of folding Slur-only posts into Neutral)
  - IdentityDirectedAbuse: abuse against an identity group (race, gender, religion, etc.)
  - AffiliationDirectedAbuse: abuse against people grouped by voluntary affiliation \
(profession, politics, ideology, etc.)
  - PersonDirectedAbuse: abuse against a specific identifiable individual
  - CounterSpeech: speech that challenges or condemns abuse already in the thread

You will be given three kinds of evidence:
  1. CODEBOOK: relevant definitions from the annotation guidelines
  2. EXEMPLARS: previously labeled comments with similar wording
  3. CONTEXT: the surrounding conversation (parent comment, siblings, original submission)

Use all three to decide. If the target requires the conversation to understand who or \
what is being attacked, prefer labels other than Neutral. Output JSON only, no prose."""


@dataclass
class PromptBundle:
    system: str
    user: str
    target_id: str
    gold_label: str | None = None       # only set when constructing training data


def _format_codebook(hits: Sequence[SearchHit]) -> str:
    if not hits:
        return "(none retrieved)"
    out = []
    for h in hits:
        p = h.payload
        out.append(f"[{p['section']}]\n{p['text'].strip()}")
    return "\n\n".join(out)


def _format_exemplars(hits: Sequence[SearchHit]) -> str:
    if not hits:
        return "(none retrieved)"
    out = []
    for i, h in enumerate(hits, 1):
        p = h.payload
        # Collapse multi-label annotations to a compact string
        primaries = sorted({a["primary"] for a in p["annotations"]})
        targets = sorted({a["target"] for a in p["annotations"] if a.get("target") and a["target"] != "NA"})
        contexts = sorted({a["context"] for a in p["annotations"] if a.get("context") and a["context"] != "NA"})
        label_str = "; ".join(primaries)
        if targets:
            label_str += f"  (targets: {', '.join(targets)})"
        if contexts:
            label_str += f"  [{', '.join(contexts)}]"
        text = (p["text"] or "").replace("\n", " ").strip()
        if len(text) > 400:
            text = text[:399] + "…"
        out.append(f"Example {i}:\n  Comment: \"{text}\"\n  Label  : {label_str}")
    return "\n\n".join(out)


def _format_conversation(neighbors: Sequence[Neighbor]) -> str:
    if not neighbors:
        return "(no surrounding conversation available)"
    out = []
    for n in neighbors:
        label = {
            "parent_hop1": "Parent",
            "parent_hop2": "Grandparent",
            "parent_hop3": "Great-grandparent",
            "sibling": "Sibling reply",
            "root_submission": "Original submission",
        }.get(n.role, n.role)
        out.append(f"[{label}] \"{n.text}\"")
    return "\n".join(out)


def build_prompt(
    target_id: str,
    target_text: str,
    codebook_hits: Sequence[SearchHit],
    exemplar_hits: Sequence[SearchHit],
    conv_neighbors: Sequence[Neighbor],
    gold_label: str | None = None,
    skip_system: bool = False,
) -> PromptBundle:
    user = f"""# CODEBOOK (relevant annotation guidelines)

{_format_codebook(codebook_hits)}

# EXEMPLARS (similar comments with their gold labels)

{_format_exemplars(exemplar_hits)}

# CONTEXT (surrounding conversation)

{_format_conversation(conv_neighbors)}

# TARGET COMMENT (the one you must classify)

"{target_text}"

# TASK

Output a JSON object with these fields:
  - "primary": one of {PRIMARY_LABELS}
  - "rationale": a short justification (one sentence) referencing the codebook or context
  - "target_group": the attacked group/person if applicable, else null
  - "context_needed": "CurrentContent" if the target comment is enough on its own,
                      "PreviousContent" if you needed the conversation, else null

Output the JSON object only."""
    sys_text = "" if skip_system else SYSTEM_PROMPT
    return PromptBundle(system=sys_text, user=user, target_id=target_id, gold_label=gold_label)


def format_chat(bundle: PromptBundle, tokenizer) -> str:
    """Render to a tokenizer's chat template string."""
    messages = [
        {"role": "system", "content": bundle.system},
        {"role": "user", "content": bundle.user},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def format_target_response(label: str, target_group: str | None = None,
                           context_needed: str | None = None,
                           rationale: str = "") -> str:
    """Render the gold answer in the same JSON schema the model is asked to produce."""
    import json as _json
    return _json.dumps({
        "primary": label,
        "rationale": rationale or f"Matches the CAD codebook definition of {label}.",
        "target_group": target_group,
        "context_needed": context_needed,
    }, ensure_ascii=False)
