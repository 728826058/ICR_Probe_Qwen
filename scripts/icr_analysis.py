"""
ICR Probe 分析脚本

针对以下 pipeline 配置的实证分析：
- 模型: Qwen3-4B-Instruct-2507
- 数据: halueval_qa_100.jsonl
- max_length: 128, top_k: 20, pooling: mean

所有中间结果和图表保存到 output/ 目录。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import logging
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, auc, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from src.data_utils import collect_stepwise_inputs
from src.icr_score import ICRScore
from src.icr_probe import ICRProbeTrainer
from src.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 12

# ============ 配置 ============
MODEL_PATH = '/workspace/tmp/Qwen/Qwen3-4B-Instruct-2507'
DATA_JSONL = PROJECT_ROOT / 'data' / 'halueval_qa.jsonl'
SAVE_DIR   = PROJECT_ROOT / 'runs' / 'halueval_fullseq'
OUTPUT_DIR = PROJECT_ROOT / 'output' / 'halueval_fullseq'
MAX_LENGTH = 128
TOP_K      = 20
POOLING    = 'mean'
BATCH_SIZE = 8
NUM_EPOCHS = 10
LR         = 1e-3
WEIGHT_DECAY = 1e-5
HALU_THRESHOLD = 0.5


def setup_output_dirs():
    """创建输出目录结构。"""
    dirs = {
        'root': OUTPUT_DIR,
        'data': OUTPUT_DIR / 'data',
        'figures': OUTPUT_DIR / 'figures',
        'model': OUTPUT_DIR / 'model',
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def load_model_and_data(device, torch_dtype):
    """加载模型和数据。"""
    logger.info('加载 tokenizer 和模型...')
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch_dtype, device_map=None
    ).to(device)
    if hasattr(model, 'set_attn_implementation'):
        model.set_attn_implementation('eager')
    model.eval()

    logger.info('加载数据...')
    data = []
    with open(DATA_JSONL) as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    logger.info(f'样本数: {len(data)}, 正例(hallucination): {sum(d["label"] for d in data)}, '
                f'负例: {sum(1 - d["label"] for d in data)}')
    return model, tokenizer, data


def build_input(prompt, response, tokenizer):
    prompt_ids = tokenizer(prompt, add_special_tokens=True, return_tensors='pt',
                           truncation=True, max_length=MAX_LENGTH)
    resp_ids = tokenizer(response, add_special_tokens=False, return_tensors='pt',
                         truncation=True, max_length=MAX_LENGTH)
    response_ids = resp_ids['input_ids'][0].tolist()
    if tokenizer.eos_token_id is not None and (
        len(response_ids) == 0 or response_ids[-1] != tokenizer.eos_token_id
    ):
        response_ids.append(tokenizer.eos_token_id)
    prompt_ids_list = prompt_ids['input_ids'][0].tolist()
    input_ids = prompt_ids_list + response_ids
    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
    attention_mask = [1] * len(input_ids)
    return (
        torch.tensor([input_ids], dtype=torch.long),
        torch.tensor([attention_mask], dtype=torch.long),
        len(prompt_ids_list),
    )


def extract_icr_scores(model, tokenizer, data, device, dirs):
    """提取所有样本的 ICR Score，保存中间结果。"""
    icr_matrices = []
    icr_vectors = []
    labels = []

    for item in tqdm(data, desc='ICR 提取'):
        input_ids, attention_mask, prompt_len = build_input(
            item['prompt'], item['response'], tokenizer
        )
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        hs_nested, attn_nested = collect_stepwise_inputs(
            model=model, input_ids=input_ids,
            attention_mask=attention_mask, prompt_len=prompt_len,
        )

        scorer = ICRScore(
            hidden_states=hs_nested, attentions=attn_nested,
            core_positions={
                'user_prompt_start': 0,
                'user_prompt_end': prompt_len,
                'response_start': prompt_len,
            },
            icr_device=device, skew_threshold=3, entropy_threshold=3,
        )
        icr_scores, _ = scorer.compute_icr(
            top_k=TOP_K, top_p=None, pooling=POOLING,
            attention_uniform=False, hidden_uniform=False, use_induction_head=False,
        )

        mat = torch.tensor(icr_scores, dtype=torch.float32)
        mat = torch.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
        icr_matrices.append(mat.numpy())
        icr_vectors.append(mat.mean(dim=1).numpy())
        labels.append(int(item['label']))

    icr_vectors = np.stack(icr_vectors)
    labels = np.array(labels)
    logger.info(f'提取完成: {icr_vectors.shape[0]} 样本, {icr_vectors.shape[1]} 层')

    # 保存中间数据
    np.save(dirs['data'] / 'icr_vectors.npy', icr_vectors)
    np.save(dirs['data'] / 'labels.npy', labels)
    torch.save(icr_matrices, dirs['data'] / 'icr_matrices.pt')
    logger.info(f'ICR 数据已保存到 {dirs["data"]}')

    return icr_vectors, labels, icr_matrices


def plot_layer_stability(icr_vectors, dirs):
    """绘制 Layer-wise ICR Score 稳定性。"""
    num_layers = icr_vectors.shape[1]
    mean_curve = icr_vectors.mean(axis=0)
    std_curve = icr_vectors.std(axis=0)
    x = np.arange(num_layers)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(x, mean_curve, color='blue', linestyle='--', linewidth=2.5, label='Mean')
    ax.fill_between(x, mean_curve - 1.5 * std_curve, mean_curve + 1.5 * std_curve,
                    color='blue', alpha=0.15, label='±1.5 Std')
    ax.set_title('Layer-wise ICR Score Evolution', fontsize=24, pad=12)
    ax.set_xlabel('Layer', fontsize=20, labelpad=10)
    ax.set_ylabel('ICR Score', fontsize=20, labelpad=10)
    ax.tick_params(labelsize=16)
    ax.legend(fontsize=16, loc='upper right')
    ax.grid(True, axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()

    path = dirs['figures'] / 'layer_icr_stability.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'已保存: {path}')


def plot_layerwise_auroc(icr_vectors, labels, dirs):
    """计算并绘制 Layer-wise AUROC。返回 auroc 列表和最佳层。"""
    num_layers = icr_vectors.shape[1]
    auroc_per_layer = []
    for l in range(num_layers):
        score = roc_auc_score(labels, icr_vectors[:, l])
        score = max(score, 1 - score)
        auroc_per_layer.append(score)

    best_layer = int(np.argmax(auroc_per_layer))
    logger.info(f'最佳层: {best_layer}, AUROC = {auroc_per_layer[best_layer]:.4f}')

    # 保存 AUROC 数据
    auroc_df = pd.DataFrame({'layer': range(num_layers), 'auroc': auroc_per_layer})
    auroc_df.to_csv(dirs['data'] / 'layerwise_auroc.csv', index=False)

    # 绘图
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(range(num_layers), auroc_per_layer, marker='o', linestyle='-',
            color='b', linewidth=2.5, label='AUROC')
    ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.6)
    ax.set_xlabel('Layer', fontsize=20, labelpad=10)
    ax.set_ylabel('AUROC', fontsize=20, labelpad=10)
    ax.set_title('Layer-wise AUROC', fontsize=24, pad=12)
    ax.tick_params(labelsize=16)
    ax.legend(fontsize=16)
    ax.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()

    path = dirs['figures'] / 'layerwise_auroc.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'已保存: {path}')

    return auroc_per_layer, best_layer


def plot_best_layer_distribution(icr_vectors, labels, best_layer, auroc_per_layer, dirs):
    """绘制最佳层的 ICR Score 密度分布。"""
    palette = {'Non-Hallucination': 'blue', 'Hallucination': 'green'}
    df = pd.DataFrame({
        'ICR Score': icr_vectors[:, best_layer],
        'Label': ['Hallucination' if l == 1 else 'Non-Hallucination' for l in labels],
    })

    fig, ax = plt.subplots(figsize=(14, 7))
    sns.histplot(
        data=df, x='ICR Score', hue='Label', bins=40,
        kde=False, stat='density', common_norm=False,
        palette=palette, alpha=0.4, edgecolor='none',
        hue_order=['Non-Hallucination', 'Hallucination'], ax=ax,
    )
    ax.set_title(f'ICR Score Distribution (Layer {best_layer}, '
                 f'AUROC={auroc_per_layer[best_layer]:.2f})', fontsize=22, pad=12)
    ax.set_xlabel('ICR Score', fontsize=20, labelpad=10)
    ax.set_ylabel('Density', fontsize=20, labelpad=10)
    ax.tick_params(labelsize=16)
    ax.legend(fontsize=16)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()

    path = dirs['figures'] / 'best_layer_distribution.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'已保存: {path}')


def plot_label_comparison(icr_vectors, labels, dirs):
    """绘制逐层均值分组对比柱状图。"""
    num_layers = icr_vectors.shape[1]
    mean_halu = icr_vectors[labels == 1].mean(axis=0)
    mean_correct = icr_vectors[labels == 0].mean(axis=0)

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(num_layers)
    width = 0.35
    ax.bar(x - width / 2, mean_correct, width, label='Non-Hallucination', color='blue', alpha=0.6)
    ax.bar(x + width / 2, mean_halu, width, label='Hallucination', color='green', alpha=0.6)
    ax.set_xlabel('Layer', fontsize=20, labelpad=10)
    ax.set_ylabel('Mean ICR Score', fontsize=20, labelpad=10)
    ax.set_title('Layer-wise Mean ICR Score by Label', fontsize=22, pad=12)
    ax.tick_params(labelsize=14)
    ax.legend(fontsize=16)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()

    path = dirs['figures'] / 'label_comparison.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'已保存: {path}')


def train_probe(icr_vectors, labels, dirs):
    """训练 ICR Probe 并保存模型。返回 trainer。"""
    X = torch.tensor(icr_vectors, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    logger.info(f'Train: {len(X_train)}, Val: {len(X_val)}, Input dim: {X.shape[1]}')

    cfg = Config(
        data_dir=str(DATA_JSONL),
        save_dir=str(dirs['model']),
        batch_size=BATCH_SIZE,
        num_epochs=NUM_EPOCHS,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        halu_threshold=HALU_THRESHOLD,
    )

    trainer = ICRProbeTrainer(train_loader=train_loader, val_loader=val_loader, config=cfg)
    trainer.setup_model()
    trainer.train()

    return trainer, val_loader


def plot_roc_curve(trainer, val_loader, dirs):
    """绘制验证集 ROC 曲线，保存指标。"""
    palette = {'Non-Hallucination': 'blue', 'Hallucination': 'green'}
    probe_device = next(trainer.model.parameters()).device
    trainer.model.eval()

    val_preds = []
    val_labels_list = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(probe_device)
            out = trainer.model(xb).squeeze().cpu().numpy()
            val_preds.extend(out.tolist() if out.ndim > 0 else [out.item()])
            val_labels_list.extend(yb.numpy().tolist())

    val_preds = np.array(val_preds)
    val_labels_arr = np.array(val_labels_list)

    fpr, tpr, thresholds = roc_curve(val_labels_arr, val_preds)
    roc_auc_val = auc(fpr, tpr)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]

    # ROC 曲线
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(fpr, tpr, color='blue', linewidth=2.5, label=f'ROC (AUC = {roc_auc_val:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.scatter(fpr[optimal_idx], tpr[optimal_idx], color='red', s=100, zorder=5,
               label=f'Optimal threshold = {optimal_threshold:.3f}')
    ax.set_xlabel('FPR', fontsize=18)
    ax.set_ylabel('TPR', fontsize=18)
    ax.set_title('ICR Probe ROC Curve', fontsize=22, pad=12)
    ax.tick_params(labelsize=14)
    ax.legend(fontsize=14, loc='lower right')
    ax.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()

    path = dirs['figures'] / 'roc_curve.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'已保存: {path}')

    # 最终指标
    preds_binary = (val_preds >= optimal_threshold).astype(int)
    f1 = f1_score(val_labels_arr, preds_binary)
    acc = (preds_binary == val_labels_arr).mean()
    metrics = {
        'auc': float(roc_auc_val),
        'f1': float(f1),
        'accuracy': float(acc),
        'optimal_threshold': float(optimal_threshold),
    }
    metrics_path = dirs['data'] / 'probe_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f'AUC: {roc_auc_val:.4f}, F1: {f1:.4f}, Accuracy: {acc:.4f}, '
                f'Threshold: {optimal_threshold:.4f}')
    logger.info(f'指标已保存到 {metrics_path}')

    # Probe 预测分布
    df_probe = pd.DataFrame({
        'Prediction': val_preds,
        'Label': ['Hallucination' if l == 1 else 'Non-Hallucination' for l in val_labels_arr],
    })

    fig, ax = plt.subplots(figsize=(14, 7))
    sns.histplot(
        data=df_probe, x='Prediction', hue='Label', bins=30,
        kde=True, stat='density', common_norm=False,
        palette=palette, alpha=0.4, edgecolor='none',
        hue_order=['Non-Hallucination', 'Hallucination'], ax=ax,
    )
    ax.axvline(x=optimal_threshold, color='red', linestyle='--', linewidth=2,
               label=f'Threshold={optimal_threshold:.3f}')
    ax.set_title('ICR Probe Prediction Distribution', fontsize=22, pad=12)
    ax.set_xlabel('Probe Output', fontsize=20, labelpad=10)
    ax.set_ylabel('Density', fontsize=20, labelpad=10)
    ax.tick_params(labelsize=16)
    ax.legend(fontsize=14)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()

    path = dirs['figures'] / 'probe_prediction_distribution.png'
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'已保存: {path}')


def main():
    dirs = setup_output_dirs()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch_dtype = torch.float16 if device.type == 'cuda' else torch.float32
    logger.info(f'device: {device}, dtype: {torch_dtype}')

    model, tokenizer, data = load_model_and_data(device, torch_dtype)

    # 1. ICR Score 提取
    icr_vectors, labels, _ = extract_icr_scores(model, tokenizer, data, device, dirs)

    # 释放模型显存
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Layer-wise 稳定性
    plot_layer_stability(icr_vectors, dirs)

    # 3. 区分幻觉的能力
    auroc_per_layer, best_layer = plot_layerwise_auroc(icr_vectors, labels, dirs)
    plot_best_layer_distribution(icr_vectors, labels, best_layer, auroc_per_layer, dirs)
    plot_label_comparison(icr_vectors, labels, dirs)

    # 4. Probe 训练与评估
    trainer, val_loader = train_probe(icr_vectors, labels, dirs)
    plot_roc_curve(trainer, val_loader, dirs)

    logger.info(f'全部完成，结果保存在 {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
