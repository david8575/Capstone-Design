"""
시스템 일괄 실행 + 채점

- 영상마다 예측 한 줄씩 data/preds/{system}_{split}.jsonl 에 즉시 저장 -> 끊겨도 이어서 실행
- 오류 난 영상은 rate_a=None (채점 시 50:50 + coverage 감소), 다음 실행 때 재시도
- 집계 지표만 eval/results/{system}_{split}.json 으로 저장 (공개)

실행 (AI 폴더에서):
  python -m eval.run_system original --split dev --limit 5   # 시험 (결과 파일 저장 안 함)
  python -m eval.run_system original --split dev             # 전체 (이어서 실행)
"""
import argparse
import json
import platform
import statistics
import time
import traceback
import sys
from collections import Counter
from importlib.metadata import PackageNotFoundError, version

from eval.dataset import RESULTS_DIR, load_labels, load_split, load_types
from eval.labels import AI_DIR
from eval.metrics import compute_metrics, compute_user_metrics

PREDS_DIR = AI_DIR / "data" / "preds"

# 원본 어댑터 기반 변형 (3단계 누적 개선, 각 단계는 이전 단계를 포함)
#  - original    : 개선 전 (git 태그 baseline-original 시점의 app 코드로 측정)
#  - s3_1_cache  : YOLO 결과 재사용 (분석 출력은 원본과 동일해야 함)
ORIGINAL_VARIANTS = {
    "original": {},
    "s3_0_nocache": {"yolo_cache": False},
    "s3_1_cache": {},
    "s3_2_bugfix": {},
    "s3_3_sentence": {"place_in_sentence": True, "explicit_flags": True},
    "s3_4_filter": {"place_in_sentence": True, "explicit_flags": True, "place_filter": True},
}


def get_system(name: str):
    """시스템 이름 -> (predict 함수, 설정 기록). import 는 필요할 때만 (시스템마다 의존성이 다름)"""
    if name in ORIGINAL_VARIANTS:
        from eval import original_adapter
        from eval.type_index import EMBED_MODEL
        from functools import partial
        opts = ORIGINAL_VARIANTS[name]
        return partial(original_adapter.predict, **opts), {
            "llm_model": original_adapter.LLM_MODEL,
            "embed_model": EMBED_MODEL,
            "llm_options": {"temperature": 0, "think": False},
            "search_k": 5,
            "place_filter": opts.get("place_filter", False),
            "variant": name,
            "options": opts,
        }
    raise ValueError(f"알 수 없는 시스템: {name}")


def lib_versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ["torch", "ultralytics", "opencv-python", "numpy", "norfair", "ollama"]:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def load_preds(path) -> dict[str, dict]:
    """jsonl -> video_name 별 마지막 기록 (재시도한 경우 최신 것)"""
    if not path.exists():
        return {}
    preds = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            preds[p["video_name"]] = p
    return preds


def summarize(preds: list[dict]) -> dict:
    """지표 외 진단 정보: 오류 수, 예측 쏠림, 처리 시간"""
    ok = [p for p in preds if "error" not in p]
    secs = [p["total_seconds"] for p in preds]
    top1 = Counter(p["types"][0] for p in ok if p.get("types"))
    out = {
        "n_errors": len(preds) - len(ok),
        "top1_type_distinct": len(top1),
        "top1_type_most_common": top1.most_common(5),
        "seconds_median": round(statistics.median(secs), 2),
        "seconds_mean": round(statistics.mean(secs), 2),
        "seconds_total_min": round(sum(secs) / 60, 1),
    }

    yolo = [p["yolo"] for p in ok if p.get("yolo") and p["yolo"]["calls"] is not None]
    if yolo:
        out["yolo_requests_mean"] = round(statistics.mean(y["requests"] for y in yolo), 1)
        out["yolo_calls_mean"] = round(statistics.mean(y["calls"] for y in yolo), 1)

    if any("needs_confirmation" in p for p in ok):
        out["needs_confirmation_rate"] = round(
            sum(bool(p.get("needs_confirmation")) for p in ok) / len(ok), 4
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    names = load_split(args.split)
    if args.limit:
        names = names[: args.limit]
    labels = {r["video_name"]: r for r in load_labels()}
    types = load_types()
    predict, config = get_system(args.system)

    path = PREDS_DIR / f"{args.system}_{args.split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {n for n, p in load_preds(path).items() if "error" not in p}
    todo = [n for n in names if n not in done]
    print(f"{args.system}/{args.split}: {len(names)}개 중 완료 {len(names) - len(todo)}, 남은 {len(todo)}")

    lock = path.with_suffix(".lock")

    if lock.exists():
        sys.exit(f"이미 실행 중: {lock}\n(실행 중이 아니라면 이 파일을 지우고 다시 실행)")

    lock.touch()

    try:
        with path.open("a", encoding="utf-8") as f:
                for i, name in enumerate(todo, 1):
                    t0 = time.perf_counter()
                    try:
                        pred = predict(labels[name], types)
                    except Exception as e:
                        traceback.print_exc()
                        pred = {"video_name": name, "rate_a": None, "types": None,
                                "error": f"{type(e).__name__}: {e}"}
                    pred["total_seconds"] = round(time.perf_counter() - t0, 2)
                    f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"[{i}/{len(todo)}] {name}  예측 A {pred['rate_a']} / 정답 A {labels[name]['rate_a']}"
                          f"  ({pred['total_seconds']}s)", flush=True)
    finally:
        lock.unlink(missing_ok=True)

    all_preds = load_preds(path)
    preds = [all_preds[n] for n in names]
    result = {
        "system": args.system,
        "split": args.split,
        "config": config,
        "versions": lib_versions(),
        "metrics": compute_metrics(preds, labels),
        "diagnostics": summarize(preds),
        "user_view": {
            "assume_A": compute_user_metrics(preds, labels, "A"), 
            "assume_B": compute_user_metrics(preds, labels, "B"),
        }
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.limit:
        print("\n(--limit 시험 실행: 결과 파일 저장 안 함)")
    else:
        out = RESULTS_DIR / f"{args.system}_{args.split}.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n저장: {out}")


if __name__ == "__main__":
    main()