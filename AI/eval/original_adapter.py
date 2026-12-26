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
from collections import defaultdict

import ollama
from dotenv import load_dotenv

from app.services.vehicle_to_vehicle import VehicleToVehicleAnalyzer
from eval.dataset import load_labels, load_split, load_types
from eval.labels import AI_DIR
from eval.type_index import search

load_dotenv(AI_DIR / ".env")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma4:31b")
_client = ollama.Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))

# 장소 폴더 -> 사고유형 표와 같은 표기 (검색 시 표 설명과 단어가 맞도록)
PLACE_TEXT = {
    "사거리교차로(신호등있음)": "사거리교차로(신호등 있음)",
    "사거리교차로(신호등없음)": "사거리교차로(신호등 없음)",
    "고속도로(자동차전용도로)포함": "고속도로(자동차 전용도로)",
    "주차장(또는차도가아닌장소)": "주차장(또는 차도가 아닌 장소)",
    "T자형교차로": "T자형 교차로",
    "직선도로": "직선 도로",
}
_place_types = None

def place_candidates(place_folder: str) -> set[int]:
    """Training 라벨에서 해당 장소에 등장한 사고유형 (검색 후보 / 4단계 VLM 후보)"""
    global _place_types
    if _place_types is None:
        _place_types = defaultdict(set)
        for r in load_labels():
            if r["split"] == "train":
                _place_types[r["place_folder"]].add(int(r["accident_type"]))
    return _place_types[place_folder]

def describe_flag(key: str, value) -> str | None:
    """원본 판정값 중 뜻이 모호한 것을 명확한 문장으로 (해당 없으면 None -> 원본 방식)"""
    if key == "신호위반" and isinstance(value, str) and value.startswith("신호등 없음"):
        # 원본: detect_slow_driving_obligation() 결과 True = 평균 속도 > 기준 = 서행 안 함
        if value.endswith("True"):
            return "신호등이 감지되지 않았고, 차량이 서행하지 않았습니다."
        return "신호등이 감지되지 않았고, 차량이 서행했습니다."
    if key == "선진입 여부" and isinstance(value, bool):
        # 원본: 화면 아래쪽(평균 y 최대) 차량이 먼저 진입선을 넘었으면 True
        return "화면 아래쪽 차량이 먼저 진입했습니다." if value else "상대 차량이 먼저 진입했습니다."
    return None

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


def analysis_to_sentence(analysis: dict, place: str | None = None, explicit_flags: bool = False) -> str:
    """원본 convert_analysis_to_sentence 프롬프트 (3-3 옵션: 장소 추가, 판정값 의미 명확화)"""
    factor_list = []
    if place:
        factor_list.append(f"사고 장소: {place} (상황 설명에 반드시 포함)")
    for key, value in analysis.items():
        description = describe_flag(key, value) if explicit_flags else None
        if description is not None:
            pass
        elif isinstance(value, bool):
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


def predict(row: dict, 
            types: dict, 
            place_in_sentence: bool = False, 
            explicit_flags: bool = False, 
            place_filter: bool = False,
            yolo_cache: bool = True) -> dict:
    """labels.csv 한 행 -> 예측 (eval.metrics 공통 형식 + 분석용 부가 정보)"""
    t0 = time.perf_counter()
    analyzer = VehicleToVehicleAnalyzer(
        str(AI_DIR / row["video_path"]), "차대차", road_type_of(row["place_folder"])
    )

    if not yolo_cache:
        analyzer.model = analyzer.model._model

    analysis = analyzer.analyze()
    t1 = time.perf_counter()

    # 원본 라우터와 같은 기준 ("판단 불가" 띄어쓰기는 원본처럼 못 잡음)
    needs_confirmation = any(isinstance(v, str) and "판단불가" in v for v in analysis.values())

    place = PLACE_TEXT.get(row["place_folder"], row["place_folder"]) if place_in_sentence else None
    sentence = analysis_to_sentence(analysis, place=place, explicit_flags=explicit_flags)
    t2 = time.perf_counter()

    allowed = place_candidates(row["place_folder"]) if place_filter else None
    hits = search(sentence, k=5, allowed=allowed)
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