import os
import re
import json
import math
import pathlib
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Set

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import fuzz

from sentence_transformers import SentenceTransformer
from text_extract import extract_text_from_file
from llm_clients import make_llm_client

default_weights = dict(semantic=0.6, required=0.3, nice=0.1, llm=0.2)

@dataclass
class ScoreItem:
    candidate: str
    source: str
    semantic: float
    required: float
    nice: float
    overall: float
    missing_skills: List[str]
    evidence: List[str]
    llm_semantic: Optional[float] = None

class CVMatcher:
    def __init__(
        self,
        embedding_model_path: Optional[str] = None,
        use_llm: bool = False,
        llm_provider: str = "auto",
        llm_model: str = "gpt-4o-mini",
        weights: Dict[str, float] = None,
        allowed_exts: Set[str] = None,
        use_chunks: bool = True,
        chunk_chars: int = 1500,
        chunk_overlap: int = 200,
        fuzzy_skills: bool = True,
    ):
        self.weights = weights or default_weights
        self.allowed_exts = allowed_exts or {"pdf", "docx", "txt", "rtf"}
        self.use_chunks = use_chunks
        self.chunk_chars = max(200, int(chunk_chars))
        self.chunk_overlap = max(0, int(chunk_overlap))
        self.fuzzy_skills = fuzzy_skills

        model_name = embedding_model_path if embedding_model_path else "sentence-transformers/all-MiniLM-L6-v2"
        self.model = SentenceTransformer(model_name)

        self.llm = make_llm_client(llm_provider, llm_model) if use_llm else None

    # ---------------- main API ----------------
    def score_folder(
        self,
        folder_path: str,
        jd_text: str,
        required: List[str],
        nice: List[str],
        recursive: bool = True,
        max_files: int = 200
    ) -> Tuple[pd.DataFrame, List[Dict]]:
        path = pathlib.Path(folder_path).expanduser().resolve()
        if not path.exists() or not path.is_dir():
            return pd.DataFrame(), []

        files = []
        if recursive:
            for p in path.rglob("*"):
                if p.is_file() and p.suffix.lower().lstrip(".") in self.allowed_exts:
                    files.append(p)
        else:
            for p in path.iterdir():
                if p.is_file() and p.suffix.lower().lstrip(".") in self.allowed_exts:
                    files.append(p)

        files = sorted(files)[:max_files]
        if not files:
            return pd.DataFrame(), []

        jd_vec = self.embed(jd_text)

        items: List[ScoreItem] = []
        for f in files:
            text = extract_text_from_file(f)
            if not text or not text.strip():
                continue

            if self.use_chunks:
                chunks = self.make_chunks(text)
                if not chunks:
                    continue
                chunk_vecs = self.model.encode(chunks, batch_size=8, show_progress_bar=False, normalize_embeddings=True)
                sims = cosine_similarity([jd_vec], chunk_vecs)[0]
                sem = float(np.max(sims))
                best_idx = int(np.argmax(sims))
                evidence = [self.best_sentence(chunks[best_idx], required + nice)]
            else:
                cv_vec = self.embed(text)
                sem = float(cosine_similarity([jd_vec], [cv_vec])[0][0])
                evidence = [self.best_sentence(text, required + nice)]

            cv_skills = self.extract_skills(text, required + nice, fuzzy=self.fuzzy_skills)
            req_cov = coverage(required, cv_skills)
            nice_cov = coverage(nice, cv_skills)

            llm_sem = None
            missing = [s for s in required if s.lower() not in cv_skills]

            if self.llm:
                try:
                    llm_sem, missing_llm, evidence_llm = self.llm.judge(jd_text, text, required, nice)
                    if missing_llm:
                        missing = sorted(set(missing) | set([m.lower() for m in missing_llm]))
                    if evidence_llm:
                        evidence.extend([f"LLM: {e}" for e in evidence_llm][:5])
                except Exception as e:
                    # LLM failures should not break scoring
                    print("LLM judging failed:", e)

            overall = (
                self.weights.get("semantic", 0.6) * sem +
                self.weights.get("required", 0.3) * req_cov +
                self.weights.get("nice", 0.1) * nice_cov +
                (self.weights.get("llm", 0.0) * (llm_sem or 0.0))
            )

            items.append(ScoreItem(
                candidate=f.stem,
                source=str(f),
                semantic=sem,
                required=req_cov,
                nice=nice_cov,
                overall=overall,
                missing_skills=missing,
                evidence=[e for e in evidence if e],
                llm_semantic=llm_sem
            ))

        items.sort(key=lambda x: x.overall, reverse=True)

        df = pd.DataFrame([{
            "candidate": it.candidate,
            "overall": round(it.overall, 3),
            "semantic_embed": round(it.semantic, 3),
            "required_cov": round(it.required, 3),
            "nice_cov": round(it.nice, 3),
            **({"semantic_llm": round(it.llm_semantic, 3)} if it.llm_semantic is not None else {}),
            "missing_skills": ", ".join(it.missing_skills),
            "source": it.source
        } for it in items])

        details = [{
            "candidate": it.candidate,
            "source": it.source,
            "overall": it.overall,
            "semantic": it.semantic,
            "llm_semantic": it.llm_semantic,
            "required": it.required,
            "nice": it.nice,
            "missing_skills": it.missing_skills,
            "evidence": it.evidence
        } for it in items]

        return df, details

    # ---------------- embeddings ----------------
    def embed(self, text: str):
        if not text:
            return np.zeros(384, dtype=float)
        v = self.model.encode([text], batch_size=1, show_progress_bar=False, normalize_embeddings=True)[0]
        return np.array(v, dtype=float)

    # ---------------- chunking ----------------
    def make_chunks(self, text: str):
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return []
        chunks = []
        step = max(1, self.chunk_chars - self.chunk_overlap)
        for i in range(0, len(text), step):
            chunk = text[i:i+self.chunk_chars]
            chunks.append(chunk)
            if i + self.chunk_chars >= len(text):
                break
        return chunks

    def best_sentence(self, text: str, skills: List[str]) -> str:
        # naive sentence split and pick one containing the most skills
        sents = re.split(r"(?<=[.!?])\s+", text)
        best = ""
        best_hit = 0
        for s in sents:
            hit = sum(1 for k in skills if k and k.lower() in s.lower())
            if hit > best_hit and len(s) > 20:
                best_hit = hit
                best = s.strip()
        return best

    # ---------------- skills ----------------
    def extract_skills(self, text: str, skill_list: List[str], fuzzy: bool = True) -> List[str]:
        if not text:
            return []
        low = text.lower()
        found = set()
        for s in skill_list:
            s0 = s.strip().lower()
            if not s0:
                continue
            if fuzzy:
                # quick wins: direct containment
                if s0 in low:
                    found.add(s0)
                    continue
                # fuzzy single-token match
                toks = set(re.findall(r"[a-z0-9+#\.]+", low))
                best = 0
                for t in toks:
                    best = max(best, fuzz.ratio(s0, t))
                    if best >= 92:
                        found.add(s0)
                        break
                if best >= 92:
                    continue
            else:
                pattern = r"(?:^|[^a-z0-9])" + re.escape(s0) + r"(?:[^a-z0-9]|$)"
                if re.search(pattern, low):
                    found.add(s0)
        return sorted(found)

def coverage(required: List[str], have: List[str]) -> float:
    req = [x.lower() for x in required if x]
    hv = set([x.lower() for x in have if x])
    if not req:
        return 0.0
    hit = sum(1 for x in req if x in hv)
    return hit / len(req)
