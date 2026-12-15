"""
Conversation-graph hop retrieval.

For a target post identified by (info_id), we walk our prebuilt thread graph
(JSONL produced by ./external/cad_naacl2021/data/graph/build_graphs.py)
and return a structured neighborhood:
  - parent chain (up to max_hops ancestors)
  - sibling comments (same parent, optional)
  - the root submission node
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from src.utils.io import read_jsonl


@dataclass
class Neighbor:
    id: str
    role: str          # "parent_hop1" / "parent_hop2" / "sibling" / "root_submission"
    text: str
    kind: str          # "comment" / "submission"


class ConversationIndex:
    """Holds all thread graphs (across splits) keyed by (subreddit, thread_id) and node id."""

    def __init__(self):
        # node lookup: info_id -> (graph_dict, node_dict)
        self._node: dict[str, tuple[dict, dict]] = {}

    def add_graphs(self, graphs: Iterable[dict]) -> None:
        for g in graphs:
            for n in g["nodes"]:
                self._node[n["id"]] = (g, n)

    @classmethod
    def from_jsonl_paths(cls, paths: Iterable[str | Path]) -> "ConversationIndex":
        ci = cls()
        for p in paths:
            ci.add_graphs(read_jsonl(p))
        return ci

    def has(self, info_id: str) -> bool:
        return info_id in self._node

    def hop_retrieve(
        self,
        info_id: str,
        max_hops: int = 2,
        include_siblings: bool = True,
        include_root: bool = True,
        text_truncate: int = 400,
    ) -> list[Neighbor]:
        """Return neighborhood for `info_id` in dependency-friendly order."""
        if info_id not in self._node:
            return []
        graph, node = self._node[info_id]
        nodes_by_id = {n["id"]: n for n in graph["nodes"]}

        out: list[Neighbor] = []
        seen: set[str] = {info_id}

        # 1) parent chain — closest first
        cur_id = node.get("parent_id")
        hop = 1
        while cur_id and hop <= max_hops:
            if cur_id in seen:
                break
            seen.add(cur_id)
            parent = nodes_by_id.get(cur_id)
            if parent is None:
                break
            out.append(Neighbor(
                id=cur_id,
                role=f"parent_hop{hop}",
                text=_truncate(parent.get("meta_text", ""), text_truncate),
                kind=parent.get("kind", "comment"),
            ))
            cur_id = parent.get("parent_id")
            hop += 1

        # 2) siblings — share the same direct parent
        if include_siblings and node.get("parent_id"):
            parent_id = node["parent_id"]
            parent = nodes_by_id.get(parent_id)
            if parent is not None:
                for sib_id in parent.get("children_ids", []):
                    if sib_id in seen:
                        continue
                    sib = nodes_by_id.get(sib_id)
                    if sib is None:
                        continue
                    seen.add(sib_id)
                    out.append(Neighbor(
                        id=sib_id,
                        role="sibling",
                        text=_truncate(sib.get("meta_text", ""), text_truncate),
                        kind=sib.get("kind", "comment"),
                    ))

        # 3) root submission(s) — useful for "what's the OP about?"
        if include_root:
            for rid in graph.get("root_ids", []):
                if rid in seen:
                    continue
                seen.add(rid)
                root = nodes_by_id.get(rid)
                if root is None:
                    continue
                if root.get("kind") != "submission":
                    continue
                out.append(Neighbor(
                    id=rid,
                    role="root_submission",
                    text=_truncate(root.get("meta_text", ""), text_truncate),
                    kind="submission",
                ))

        return out


def _truncate(s: str, n: int) -> str:
    s = (s or "").replace("\n", " ").strip()
    if len(s) > n:
        s = s[: n - 1] + "…"
    return s
