"""
두 시스템의 영상별 예측 비교 (회귀 확인, 새로 맞힘/틀림, 속도)

실행 (AI 폴더에서): python -m eval.compare_preds original s3_1_cache --split dev
"""
import argparse

from eval.dataset import load_labels, load_split
from eval.run_system import PREDS_DIR, load_preds

FIELDS = ["analysis", "sentence", "types", "rate_a"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    args = ap.parse_args()

    gts = {r["video_name"]: r for r in load_labels()}
    A = load_preds(PREDS_DIR / f"{args.a}_{args.split}.jsonl")
    B = load_preds(PREDS_DIR / f"{args.b}_{args.split}.jsonl")
    common = [n for n in load_split(args.split) if n in A and n in B]
    print(f"{args.a} vs {args.b}: 공통 영상 {len(common)}개")

    for f in FIELDS:
        same = sum(A[n].get(f) == B[n].get(f) for n in common)
        print(f"  {f:10s} 동일 {same}/{len(common)}")

    correct = lambda p, n: p.get("rate_a") == int(gts[n]["rate_a"])
    gained = [n for n in common if not correct(A[n], n) and correct(B[n], n)]
    lost = [n for n in common if correct(A[n], n) and not correct(B[n], n)]
    print(f"과실 정확 일치: 새로 맞힘 {len(gained)}, 새로 틀림 {len(lost)}")

    sa = sum(A[n]["total_seconds"] for n in common)
    sb = sum(B[n]["total_seconds"] for n in common)
    print(f"처리 시간 합계: {sa / 60:.1f}분 -> {sb / 60:.1f}분 ({sa / sb:.2f}배)")


if __name__ == "__main__":
    main()