"""
사고유형 표 -> bge-m3 임베딩 색인 (RAG 검색 대상)

검색 대상 = Training 차대차 라벨에 실제로 등장하는 사고유형
(표의 object 열은 PDF 추출 오류로 신뢰 불가 -> 라벨 기준으로 정의)

실행 (AI 폴더에서): python -m eval.type_index
"""
import os
from collections import Counter

import numpy as np
import ollama
from dotenv import load_dotenv

from eval.dataset import load_labels, load_types
from eval.labels import AI_DIR

load_dotenv(AI_DIR / ".env")

INDEX_DIR = AI_DIR / "data" / "index"         
INDEX_NPZ = INDEX_DIR / "type_index.npz"
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")

_client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))
_cache = None


def embed(texts: list[str]) -> np.ndarray:
    """텍스트 -> L2 정규화된 임베딩 (정규화했으므로 내적 = 코사인 유사도)"""
    resp = _client.embed(model=EMBED_MODEL, input=texts)
    vecs = np.asarray(resp["embeddings"], dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def build() -> None:
    train = [r for r in load_labels() if r["split"] == "train"]
    freq = Counter(int(r["accident_type"]) for r in train)
    types = load_types()

    ids = sorted(freq)
    texts = [types[t]["description"] for t in ids]
    vecs = embed(texts)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        INDEX_NPZ,
        ids=np.array(ids),
        vecs=vecs,
        train_freq=np.array([freq[t] for t in ids]),
        model=np.array(EMBED_MODEL),
    )
    print(f"저장: {INDEX_NPZ}  (사고유형 {len(ids)}종, 차원 {vecs.shape[1]}, 모델 {EMBED_MODEL})")


def search(query: str, k: int = 5, allowed: set[int] | None = None) -> list[tuple[int, float]]:
    """질의 문장과 가장 비슷한 사고유형 k개 -> [(type_id, 유사도), ...]"""
    global _cache
    if _cache is None:
        z = np.load(INDEX_NPZ)
        _cache = (z["ids"], z["vecs"])
    ids, vecs = _cache

    scores = vecs @ embed([query])[0]

    if allowed is not None:
        scores = np.where(np.isin(ids, list(allowed)), scores, -np.inf)

    top = np.argsort(-scores)[:k]
    return [(int(ids[i]), float(scores[i])) for i in top]


def main():
    build()

    types = load_types()
    queries = [
        "사거리 교차로에서 직진하는 차량과 맞은편에서 좌회전하는 차량이 충돌",
        "고속도로에서 앞서가는 차량을 뒤에서 추돌",
        "직선 도로에서 옆 차로 차량이 갑자기 차로를 변경하다 충돌",
    ]
    for q in queries:
        print(f"\nQ: {q}")
        for t, s in search(q, k=3):
            print(f"  {s:.3f}  [{t:3d}] {types[t]['description']}  ({types[t]['rate_a']}:{types[t]['rate_b']})")


if __name__ == "__main__":
    main()