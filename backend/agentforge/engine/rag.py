from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


_WORD_RE = re.compile(r"[a-zA-Z0-9_+#.-]+|[\u4e00-\u9fff]+")


def tokenize_cjk_en(text: str) -> List[str]:
    """Mixed Chinese-English tokenizer: English words + CJK unigrams & bigrams for crisp BM25/vector matching."""
    tokens: List[str] = []
    for seg in _WORD_RE.findall((text or "").lower()):
        if seg.isascii():
            tokens.append(seg)
        else:
            # Emit individual CJK characters and overlapping bigrams for technical terms (e.g. 自动泊车 / 报销合规)
            chars = list(seg)
            tokens.extend(chars)
            for i in range(len(chars) - 1):
                tokens.append(chars[i] + chars[i + 1])
    return tokens


@dataclass
class KnowledgeDoc:
    doc_id: str
    title: str
    content: str
    domain: str = "general"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalHit:
    doc_id: str
    title: str
    content: str
    domain: str
    score: float
    bm25_rank: int
    vector_rank: int


class HybridRAGEngine:
    """
    Zero-external-API-dependency Hybrid Retrieval Engine combining:
      1. Okapi BM25 sparse lexical scoring (k1=1.5, b=0.75)
      2. Deterministic hashed n-gram + IDF weighted dense vector cosine similarity (numpy)
      3. Reciprocal Rank Fusion (RRF, k=60) + optional domain filtering
      4. Grounding/Citation verification to detect ungrounded answers
    """

    def __init__(self, vector_dim: int = 384, k1: float = 1.5, b: float = 0.75, rrf_k: int = 60) -> None:
        self.vector_dim = vector_dim
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self.docs: List[KnowledgeDoc] = []
        self._doc_tokens: List[List[str]] = []
        self._doc_tfs: List[Counter] = []
        self._df: Counter = Counter()
        self._avgdl: float = 1.0
        self._doc_matrix: np.ndarray = np.zeros((0, vector_dim), dtype=np.float32)

    def index_documents(self, docs: Sequence[KnowledgeDoc]) -> int:
        self.docs = list(docs)
        self._doc_tokens = []
        self._doc_tfs = []
        self._df = Counter()

        for doc in self.docs:
            toks = tokenize_cjk_en(f"{doc.title} {doc.title} {doc.content}")
            self._doc_tokens.append(toks)
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            for term in tf.keys():
                self._df[term] += 1

        total_len = sum(len(t) for t in self._doc_tokens)
        self._avgdl = (total_len / len(self.docs)) if self.docs else 1.0

        # Build L2-normalized dense embeddings with IDF weighting + signed feature hashing
        mat = np.zeros((len(self.docs), self.vector_dim), dtype=np.float32)
        for idx, tf in enumerate(self._doc_tfs):
            mat[idx] = self._encode_tf(tf)
        self._doc_matrix = mat
        return len(self.docs)

    def _idf(self, term: str) -> float:
        n = len(self.docs)
        df = self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def _hash_bucket(self, token: str) -> Tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return val % self.vector_dim, sign

    def _encode_tf(self, tf: Counter) -> np.ndarray:
        vec = np.zeros(self.vector_dim, dtype=np.float32)
        for term, count in tf.items():
            # Dense channel emphasizes semantic bigrams & longer words over single CJK chars
            weight = (1.0 + math.log(count)) * (1.0 + 0.5 * self._idf(term))
            if len(term) >= 2:
                weight *= 1.4
            bucket, sign = self._hash_bucket(term)
            vec[bucket] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
        return vec

    def _bm25_scores(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(len(self.docs), dtype=np.float64)
        for i, tf in enumerate(self._doc_tfs):
            dl = len(self._doc_tokens[i]) or 1
            s = 0.0
            for q in query_tokens:
                freq = tf.get(q, 0)
                if freq == 0:
                    continue
                idf = self._idf(q)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                s += idf * (freq * (self.k1 + 1.0)) / denom
            scores[i] = s
        return scores

    def _vector_scores(self, query_tokens: List[str]) -> np.ndarray:
        if len(self.docs) == 0:
            return np.zeros(0, dtype=np.float64)
        q_vec = self._encode_tf(Counter(query_tokens))
        return (self._doc_matrix @ q_vec).astype(np.float64)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        domain: str = "",
    ) -> List[RetrievalHit]:
        if not self.docs:
            return []

        q_tokens = tokenize_cjk_en(query)
        bm25 = self._bm25_scores(q_tokens)
        vec = self._vector_scores(q_tokens)

        candidate_indices = [
            i for i, d in enumerate(self.docs) if (not domain or d.domain == domain)
        ]
        if not candidate_indices:
            return []

        bm25_order = sorted(candidate_indices, key=lambda i: bm25[i], reverse=True)
        vec_order = sorted(candidate_indices, key=lambda i: vec[i], reverse=True)

        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        vec_rank = {idx: rank + 1 for rank, idx in enumerate(vec_order)}

        scored: List[Tuple[int, float]] = []
        for idx in candidate_indices:
            if mode == "bm25":
                score = float(bm25[idx])
            elif mode == "vector":
                score = float(vec[idx])
            else:
                # Hybrid RRF fusion + calibrated lexical bonus for exact entity queries
                rrf = (1.0 / (self.rrf_k + bm25_rank[idx])) + (1.0 / (self.rrf_k + vec_rank[idx]))
                lex_bonus = 0.002 * min(float(bm25[idx]), 25.0)
                vec_bonus = 0.015 * max(float(vec[idx]), 0.0)
                score = rrf + lex_bonus + vec_bonus
            scored.append((idx, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        results: List[RetrievalHit] = []
        for idx, score in scored[:top_k]:
            doc = self.docs[idx]
            results.append(
                RetrievalHit(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    content=doc.content,
                    domain=doc.domain,
                    score=round(score, 6),
                    bm25_rank=bm25_rank[idx],
                    vector_rank=vec_rank[idx],
                )
            )
        return results

    @staticmethod
    def verify_citation_grounding(answer: str, retrieved_hits: Sequence[RetrievalHit]) -> Dict[str, Any]:
        """Check whether cited doc IDs exist in retrieved evidence and measure token overlap grounding."""
        valid_ids = {h.doc_id for h in retrieved_hits}
        cited_ids = re.findall(r"\[([A-Za-z0-9_-]+)\]", answer or "")
        invalid_citations = [cid for cid in cited_ids if cid not in valid_ids]

        evidence_tokens = set()
        for h in retrieved_hits:
            evidence_tokens.update(t for t in tokenize_cjk_en(h.content) if len(t) >= 2)

        answer_tokens = [t for t in tokenize_cjk_en(answer) if len(t) >= 2]
        overlap = (
            sum(1 for t in answer_tokens if t in evidence_tokens) / len(answer_tokens)
            if answer_tokens
            else 0.0
        )

        grounded = (len(invalid_citations) == 0) and (overlap >= 0.35 or len(cited_ids) > 0)
        return {
            "grounded": grounded,
            "cited_ids": cited_ids,
            "invalid_citations": invalid_citations,
            "evidence_overlap": round(overlap, 4),
        }
