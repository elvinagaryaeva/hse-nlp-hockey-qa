"""Lexical, multilingual dense and fused retrieval over the block-1 chunks."""

from __future__ import annotations

import hashlib
import os
import re
from functools import cached_property, lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.benchmark.bm25 import BM25
from src.benchmark.config import ROOT
from src.benchmark.corpus import read_jsonl

E5 = "intfloat/multilingual-e5-small"
REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
WEIGHTS = "model_qint8_avx512_vnni.onnx"


class Encoder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        from huggingface_hub import hf_hub_download

        def asset(name):
            local = os.environ.get("HOCKEY_E5_DIR")
            return (
                str(Path(local) / name)
                if local
                else hf_hub_download(E5, "onnx/" + name, revision=REV)
            )

        self.tokenizer = Tokenizer.from_file(asset("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            asset(WEIGHTS), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        import numpy as np

        batches = []
        for start in range(0, len(texts), 8):
            tokens = self.tokenizer.encode_batch(texts[start : start + 8])
            ids = np.asarray([t.ids for t in tokens], dtype=np.int64)
            mask = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
            inputs = {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            }
            hidden = self.session.run(
                None, {v.name: inputs[v.name] for v in self.session.get_inputs()}
            )[0]
            pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(
                axis=1, keepdims=True
            )
            batches.append(
                (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype(
                    "float32"
                )
            )
        return np.concatenate(batches)


def fuse(*rankings):
    scores = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Index:
    def __init__(self, path, digest):
        rows = read_jsonl(path)
        self.rows = {r["chunk_id"]: r for r in rows}
        if not rows or len(rows) != len(self.rows):
            raise ValueError("Empty corpus or duplicate chunk_id")
        self.ids = list(self.rows)
        self.digest = digest

    @cached_property
    def lexical(self):
        return BM25([(cid, r["text"]) for cid, r in self.rows.items()])

    @cached_property
    def encoder(self):
        return Encoder()

    @cached_property
    def matrix(self):
        import numpy as np

        folder = ROOT / "experiments/cache/assistants"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{REV}-{self.digest}-mean-v1.npy"
        if path.exists():
            return np.load(path, allow_pickle=False)
        matrix = self.encoder.encode(
            ["passage: " + r["text"] for r in self.rows.values()]
        )
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            np.save(tmp, matrix)
        Path(tmp.name).replace(path)
        return matrix

    def search(self, question, mode, k):
        depth = min(len(self.ids), max(25, 4 * k))
        if mode != "dense":
            sparse = [cid for cid, _ in self.lexical.search(question, depth)]
            if mode == "bm25":
                return sparse[:k]
        import numpy as np

        scores = self.matrix @ self.encoder.encode(["query: " + question])[0]
        dense = [self.ids[i] for i in np.argsort(-scores, kind="stable")]
        if mode == "dense":
            return dense[:k]
        ranked = fuse(sparse, dense[:depth])
        if mode == "routed":
            scopes = [
                org
                for org, pattern in (("IIHF", r"иихф|iihf"), ("KHL", r"кхл|khl"))
                if re.search(pattern, question, re.I)
            ]
            # Keep coverage for comparisons; never discard an explicitly named league.
            full = list(dict.fromkeys(ranked + dense))
            if scopes:
                groups = [
                    [cid for cid in full if self.rows[cid]["organization"] == org]
                    for org in scopes
                ]
                return [g[i] for i in range(k) for g in groups if i < len(g)][:k]
            # Infer a document from the strongest hybrid hits, then search within it.
            votes = {}
            for rank, cid in enumerate(ranked[:5], 1):
                doc = self.rows[cid]["document_id"]
                votes[doc] = votes.get(doc, 0) + 1 / rank
            doc = max(votes, key=votes.get)
            return [cid for cid in full if self.rows[cid]["document_id"] == doc][:k]
        return ranked[:k]


@lru_cache(maxsize=3)
def _index(path, digest):
    return Index(path, digest)


def get_index(folder):
    path = Path(folder) / "chunks.jsonl"
    if not path.exists():
        matches = list(Path(folder).glob("*/chunks.jsonl"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Provide corpus_dir containing chunks.jsonl: {folder}"
            )
        path = matches[0]
    return _index(path.resolve(), hashlib.sha256(path.read_bytes()).hexdigest())
