"""Build all retrieval indexes (codebook + exemplar).

Outputs:
  <data_dir>/codebook_chunks.jsonl    (already may exist from chunker)
  <data_dir>/index/codebook/          FAISS index for codebook
  <data_dir>/index/exemplar/          FAISS index for TRAIN exemplars
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.io import load_config, ensure_dir, read_tsv
from src.data.codebook_chunker import chunk_codebook, save_chunks
from src.retrieval.embedder import Embedder
from src.retrieval.codebook_retriever import CodebookRetriever
from src.retrieval.exemplar_retriever import ExemplarRetriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--rebuild-codebook", action="store_true", help="Re-chunk codebook PDF")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = ensure_dir(cfg["paths"]["data_dir"])
    idx_root = ensure_dir(Path(data_dir) / "index")

    # 1. Codebook chunks
    chunks_path = Path(data_dir) / "codebook_chunks.jsonl"
    if args.rebuild_codebook or not chunks_path.exists():
        cb_cfg = cfg["retrieval"]["codebook"]
        sub = cb_cfg.get("subchunk_chars")
        atomic = bool(cb_cfg.get("atomic_sentences", False))
        ov = int(cb_cfg.get("overlap_sents", 1))
        print(f"Chunking codebook PDF → {chunks_path}  "
              f"(atomic_sentences={atomic}, subchunk_chars={sub}, overlap_sents={ov})")
        chunks = chunk_codebook(
            cfg["paths"]["cad_codebook_pdf"],
            subchunk_chars=sub,
            overlap_sents=ov,
            atomic_sentences=atomic,
        )
        save_chunks(chunks, chunks_path)
        print(f"  {len(chunks)} chunks")
        sizes = [len(c.text) for c in chunks]
        if sizes:
            print(f"  chunk char-size: min={min(sizes)} median={sorted(sizes)[len(sizes)//2]} max={max(sizes)}")

    # 2. Embedder
    print(f"Loading embedder: {cfg['embedder']['model']}")
    embedder = Embedder(
        model_name=cfg["embedder"]["model"],
        device=cfg["embedder"]["device"],
        normalize=cfg["embedder"]["normalize"],
        max_seq_length=cfg["embedder"].get("max_seq_length"),
        batch_size=cfg["embedder"]["batch_size"],
    )

    # 3. Codebook FAISS index
    cb_dir = ensure_dir(idx_root / "codebook")
    print(f"Building codebook FAISS index → {cb_dir}")
    cb = CodebookRetriever.build(chunks_path, embedder)
    cb.save(cb_dir)

    # 4. Exemplar FAISS index (TRAIN ONLY ⚠️)
    train_df = read_tsv(cfg["paths"]["train_tsv"])
    ex_dir = ensure_dir(idx_root / "exemplar")
    print(f"Building exemplar FAISS index from TRAIN ({len(train_df)} rows) → {ex_dir}")
    ex = ExemplarRetriever.build_from_train(train_df, embedder)
    ex.save(ex_dir)

    print("Done.")


if __name__ == "__main__":
    main()
