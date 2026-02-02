import argparse
import json
import re
from pathlib import Path

TAG_NAMES = ["entity", "relation", "sentence", "invented", "subjective", "unverifiable"]


def strip_delete(text: str) -> str:
    """移除 <delete>...</delete> 片段。"""
    return re.sub(r"<delete>.*?</delete>", "", text, flags=re.DOTALL | re.IGNORECASE)


def count_tags_and_clean(text: str):
    """
    统计目标标签的出现次数，并返回去除标签后的清理文本。
    """
    counts = {t: 0 for t in TAG_NAMES}
    # 统计标签
    for tag in TAG_NAMES:
        counts[tag] = len(re.findall(fr"<{tag}>", text, flags=re.IGNORECASE))
    # 移除所有标签（保留内部文本）
    cleaned = re.sub(r"</?[^>]+>", "", text)
    cleaned = cleaned.strip()
    return cleaned, counts


def main():
    parser = argparse.ArgumentParser(description="将 FAVA annotations.json 转换为 ICR pipeline 所需的 JSONL 格式。")
    parser.add_argument("--input", type=str, required=True, help="FAVA annotations.json 的路径")
    parser.add_argument("--output", type=str, default="data/fava.jsonl", help="输出 JSONL 路径")
    parser.add_argument("--max_pos", type=int, default=None, help="正样本数量上限（可选）")
    parser.add_argument("--max_neg", type=int, default=None, help="负样本数量上限（可选）")
    args = parser.parse_args()

    src = Path(args.input)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    with src.open() as f:
        data = json.load(f)

    positives, negatives = [], []
    for item in data:
        annotated = item.get("annotated", "")
        annotated = strip_delete(annotated)
        cleaned, counts = count_tags_and_clean(annotated)
        hallucinated = int(sum(counts.values()) > 0)
        entry = {
            "prompt": item.get("prompt", "").strip(),
            "response": cleaned if cleaned else item.get("output", "").strip(),
            "label": hallucinated,
            "model": item.get("model", ""),
            "raw_output": item.get("output", "").strip(),
            "tags": counts,
        }
        if hallucinated:
            positives.append(entry)
        else:
            negatives.append(entry)

    if args.max_pos is not None:
        positives = positives[: args.max_pos]
    if args.max_neg is not None:
        negatives = negatives[: args.max_neg]

    merged = positives + negatives
    with out.open("w") as fout:
        for e in merged:
            json.dump(e, fout)
            fout.write("\n")

    print(f"写入 {len(merged)} 个示例到 {out}")


if __name__ == "__main__":
    main()

