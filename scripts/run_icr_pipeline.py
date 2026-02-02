'''
python scripts/run_icr_pipeline.py \
  --model_path /workspace/tmp/Qwen/Qwen3-4B-Instruct-2507 \
  --data_jsonl data/halueval_qa_100.jsonl \
  --save_dir ./runs/halueval_100_fullseq \
  --max_length 128 \
  --top_k 20 --pooling mean \
  --batch_size 8 --num_epochs 1 \
  --learning_rate 1e-3 --weight_decay 1e-5 \
  --halu_threshold 0.5
'''

import sys
from pathlib import Path

# Ensure project root is on sys.path so `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import logging
from typing import List, Dict

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.data_utils import prepare_icr_inputs, collect_stepwise_inputs
from src.icr_score import ICRScore
from src.icr_probe import ICRProbeTrainer
from src.config import Config


def load_jsonl(path: Path) -> List[Dict]:
    items = []
    with path.open() as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def build_input(prompt: str, response: str, tokenizer, max_length: int):
    # 标记化提示词（添加 BOS/特殊 tokens）
    prompt_ids = tokenizer(prompt, add_special_tokens=True, return_tensors="pt", truncation=True, max_length=max_length)
    # 标记化响应，不添加 BOS；如果可用则添加 EOS
    resp_ids = tokenizer(response, add_special_tokens=False, return_tensors="pt", truncation=True, max_length=max_length)
    response_ids = resp_ids["input_ids"][0].tolist()
    if tokenizer.eos_token_id is not None and (len(response_ids) == 0 or response_ids[-1] != tokenizer.eos_token_id):
        response_ids.append(tokenizer.eos_token_id)

    prompt_ids_list = prompt_ids["input_ids"][0].tolist()
    # 拼接
    input_ids = prompt_ids_list + response_ids
    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
    attention_mask = [1] * len(input_ids)

    input_ids = torch.tensor([input_ids], dtype=torch.long)
    attention_mask = torch.tensor([attention_mask], dtype=torch.long)
    prompt_len = len(prompt_ids_list)
    total_len = input_ids.size(1)
    return input_ids, attention_mask, prompt_len, total_len


def compute_icr_vector(
    model,
    tokenizer,
    prompt: str,
    response: str,
    device: torch.device,
    top_k: int,
    top_p: float,
    pooling: str,
    use_induction_head: bool,
    max_length: int,
) -> torch.Tensor:
    input_ids, attention_mask, prompt_len, total_len = build_input(prompt, response, tokenizer, max_length)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    # 使用逐步 teacher-forced 收集来匹配 ICRScore 预期的布局。
    hs_nested, attn_nested = collect_stepwise_inputs(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_len=prompt_len,
    )

    scorer = ICRScore(
        hidden_states=hs_nested,
        attentions=attn_nested,
        core_positions={
            "user_prompt_start": 0,
            "user_prompt_end": prompt_len,
            "response_start": prompt_len,
        },
        icr_device=device,
        skew_threshold=3,
        entropy_threshold=3,
    )
    icr_scores, _ = scorer.compute_icr(
        top_k=top_k,
        top_p=top_p,
        pooling=pooling,
        attention_uniform=False,
        hidden_uniform=False,
        use_induction_head=use_induction_head,
    )
    # icr_scores: 层的列表，每个元素是生成 tokens 的列表
    icr_tensor = torch.tensor(icr_scores, dtype=torch.float32)  # shape [L, gen_len]
    nan_frac = torch.isnan(icr_tensor).float().mean().item()
    if nan_frac > 0.01:
        raise ValueError(f"ICR 张量有 {nan_frac:.2%} NaN，中止。")
    icr_tensor = torch.nan_to_num(icr_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    icr_vector = icr_tensor.mean(dim=1)  # [L]
    return icr_vector.cpu()


def main():
    parser = argparse.ArgumentParser(description="端到端 ICR 提取和 probe 训练。")
    parser.add_argument("--model_path", type=str, required=True, help="Hugging Face Causal LM 的路径。")
    parser.add_argument("--data_jsonl", type=str, required=True, help="包含 prompt, response, label (0/1) 字段的 JSONL 文件。")
    parser.add_argument("--save_dir", type=str, required=True, help="保存 probe 检查点的目录。")
    parser.add_argument("--max_length", type=int, default=512, help="prompt+response 的最大序列长度。")
    parser.add_argument("--top_k", type=int, default=20, help="ICR 的 top-k tokens（论文默认值）。")
    parser.add_argument("--top_p", type=float, default=None, help="可选的 top-p；保留 None 以使用 top-k。")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "max", "min"], help="注意力的 Head 池化方式。")
    parser.add_argument("--use_induction_head", action="store_true", help="启用 induction-head 过滤（为了忠实于论文复现，默认关闭）。")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--halu_threshold", type=float, default=0.5)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch_dtype,
        device_map=None,
    ).to(device)
    # 确保返回 attentions（sdpa 后端不支持 output_attentions）
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    model.eval()

    data = load_jsonl(Path(args.data_jsonl))
    icr_vectors = []
    labels = []

    for item in tqdm(data, desc="ICR 提取"):
        prompt = item["prompt"]
        response = item["response"]
        label = int(item["label"])
        icr_vec = compute_icr_vector(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            response=response,
            device=device,
            top_k=args.top_k,
            top_p=args.top_p,
            pooling=args.pooling,
            use_induction_head=args.use_induction_head,
            max_length=args.max_length,
        )
        icr_vectors.append(icr_vec)
        labels.append(label)

    X = torch.stack(icr_vectors, dim=0)
    y = torch.tensor(labels, dtype=torch.float32)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=args.batch_size, shuffle=False)

    cfg = Config(
        data_dir=args.data_jsonl,
        save_dir=args.save_dir,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        halu_threshold=args.halu_threshold,
    )

    trainer = ICRProbeTrainer(
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
    )
    trainer.setup_model()
    trainer.train()


if __name__ == "__main__":
    main()

