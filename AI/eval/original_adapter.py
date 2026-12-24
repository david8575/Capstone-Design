"""
원본 시스템 어댑터 (개선 전 기준선 측정용)

원본 코드는 수정하지 않고 그대로 실행 (버그 포함):
  1. app.services.vehicle_to_vehicle.VehicleToVehicleAnalyzer.analyze()
  2. 원본 convert_analysis_to_sentence 프롬프트로 상황 문장 생성
  3. 상황 문장으로 사고유형 검색 (장소 필터 없음)
  4. 1위 사고유형의 표 과실비율 = 예측

원본과 다른 점 (교체 불가피한 부분만):
  - 문장 생성: gpt-4 (temperature 0.5) -> LLM_MODEL (temperature 0, think 끔) : 재현성
  - 검색: Pinecone 판례 DB -> 사고유형 표 bge-m3 색인 (eval.type_index)
  - 판단불가 항목: 원본은 사용자에게 질문 -> 평가에서는 질문 없이 진행, needs_confirmation 으로 기록
  - similarity_search.py 는 openai/pinecone import 때문에 불러올 수 없어 프롬프트만 복사

실행 (AI 폴더에서): python -m eval.original_adapter            # dev 첫 영상
                    python -m eval.original_adapter <video_name>
"""
import json
import os
import sys
import time

import ollama
from dotenv import load_dotenv

from app.services.vehicle_to_vehicle import VehicleToVehicleAnalyzer
from eval.dataset import load_labels, load_split, load_types
from eval.labels import AI_DIR
from eval.type_index import search

load_dotenv(AI_DIR / ".env")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma4:31b")
_client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))


def road_type_of(place_folder: str) -> str:
    """
    장소 폴더 -> 원본 API 의 road_type 입력값 (사용자가 앱에서 고르던 값)
    """
    if "교차로" in place_folder:
        return "교차로"
    if place_folder.startswith("고속도로"):
        return "고속도로"
    if place_folder.startswith("주차장"):
        return "주차장"
    return "일반도로"


def analysis_to_sentence(analysis: dict) -> str:
    """
    원본 app/utils/similarity_search.py 의 convert_analysis_to_sentence 와 같은 프롬프트"""
    factor_list = []
    for key, value in analysis.items():
        if isinstance(value, bool):
            description = f"{key}은 {'발생했습니다' if value else '발생하지 않았습니다'}."
        elif isinstance(value, str) and "판단불가" in value:
            description = f"{key}은 판단할 수 없었습니다. ({value})"
        else:
            description = f"{key}: {value}"
        factor_list.append(description)

    raw_summary = "\n".join(factor_list)

    prompt = f"""
    다음은 교통사고 판단 요소들입니다. 이 요소들을 바탕으로 상황을 설명하는 한 문장을 생성해주세요:

    {raw_summary}

    상황 설명:
    """

    resp = _client.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        options={"temperature": 0},
    )
    return resp["message"]["content"].strip()


def predict(row: dict, types: dict) -> dict:
    """labels.csv 한 행 -> 예측 (eval.metrics 공통 형식 + 분석용 부가 정보)"""
    t0 = time.perf_counter()
    analyzer = VehicleToVehicleAnalyzer(
        str(AI_DIR / row["video_path"]), "차대차", road_type_of(row["place_folder"])
    )
    analysis = analyzer.analyze()
    t1 = time.perf_counter()

    # 원본 라우터와 같은 기준 ("판단 불가" 띄어쓰기는 원본처럼 못 잡음)
    needs_confirmation = any(isinstance(v, str) and "판단불가" in v for v in analysis.values())

    sentence = analysis_to_sentence(analysis)
    t2 = time.perf_counter()

    hits = search(sentence, k=5)
    t3 = time.perf_counter()

    return {
        "video_name": row["video_name"],
        "rate_a": types[hits[0][0]]["rate_a"],
        "types": [t for t, _ in hits],
        "scores": [round(s, 4) for _, s in hits],
        "road_type": road_type_of(row["place_folder"]),
        "analysis": analysis,
        "needs_confirmation": needs_confirmation,
        "sentence": sentence,
        "yolo": {
            "requests": getattr(analyzer.model, "requests",  None),
            "calls": getattr(analyzer.model, "calls", None),
        },
        "seconds": {
            "analyze": round(t1 - t0, 2),
            "sentence": round(t2 - t1, 2),
            "search": round(t3 - t2, 2),
        },
    }


def main():
    labels = {r["video_name"]: r for r in load_labels()}
    name = sys.argv[1] if len(sys.argv) > 1 else load_split("dev")[0]
    row = labels[name]

    pred = predict(row, load_types())
    print(json.dumps(pred, ensure_ascii=False, indent=2))
    print(f"\n정답: 사고유형 {row['accident_type']}, A 과실 {row['rate_a']}  "
          f"/ 예측: 사고유형 {pred['types'][0]}, A 과실 {pred['rate_a']}")


if __name__ == "__main__":
    main()