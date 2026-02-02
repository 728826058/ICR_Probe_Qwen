import torch
from typing import List, Tuple


def prepare_icr_inputs(
    hidden_states: Tuple[torch.Tensor, ...],
    attentions: Tuple[torch.Tensor, ...],
    prompt_len: int,
    total_len: int,
) -> Tuple[List[List[torch.Tensor]], List[List[torch.Tensor]]]:
    """
    将 Hugging Face 风格的输出转换为 ICRScore 所需的嵌套结构。

    Args:
        hidden_states: 长度为 L+1 的元组，每个张量形状为 (batch=1, seq_len, hidden_dim)
        attentions:    长度为 L 的元组，每个张量形状为 (batch=1, n_head, seq_len, seq_len)
        prompt_len:    提示词（用户输入）的 token 数量
        total_len:     总 token 数量，即提示词 + 生成内容的长度（实际返回的 seq_len）

    Returns:
        hs_nested:   长度为 (gen_len + 1) 的列表；
                     元素 0 是每层提示词隐藏状态的列表（形状 (1, prompt_len, hidden_dim)）；
                     元素 1..gen_len 是每个生成 token 的列表（形状 (1, 1, hidden_dim)）。
        attn_nested: 长度为 (gen_len + 1) 的列表；
                     元素 0 是每层提示词注意力图的列表（形状 (1, n_head, prompt_len, total_len)）；
                     元素 1..gen_len 是每个生成 token 的列表（形状 (1, n_head, 1, total_len)），包含该生成 token 的注意力行。
    """
    # 某些模型可能会省略嵌入层；如果长度匹配，则将第一个隐藏状态视为 layer0，
    # 并通过复制它来创建一个合成的嵌入层插槽，以保持下游形状预期。
    if len(hidden_states) == len(attentions):
        hidden_states = (hidden_states[0],) + hidden_states
    if len(hidden_states) != len(attentions) + 1:
        raise ValueError(
            f"hidden_states 长度 ({len(hidden_states)}) 必须正好比 attentions 长度 ({len(attentions)}) 大 1"
        )
    if hidden_states[0].shape[0] != 1:
        raise ValueError("当前的 ICRScore 实现仅支持 batch size 为 1。")
    if hidden_states[0].shape[1] < total_len:
        raise ValueError("hidden_states 序列长度短于 total_len。")
    if attentions[0].shape[0] != 1:
        raise ValueError("仅支持 batch size 为 1 的 attentions。")

    gen_len = total_len - prompt_len
    # 隐藏状态：构建 [input_tokens, token1, token2, ...]
    hs_nested: List[List[torch.Tensor]] = []
    # 每层的提示词切片
    hs_nested.append([h[:, :prompt_len, :].detach() for h in hidden_states])
    # 每层的生成 token 切片
    for g in range(gen_len):
        hs_nested.append([h[:, prompt_len + g : prompt_len + g + 1, :].detach() for h in hidden_states])

    # 注意力：元素 0 包含提示词行；后续元素包含每个生成 token 的行。
    attn_nested: List[List[torch.Tensor]] = []
    total_slice = slice(0, total_len)
    prompt_rows = slice(0, prompt_len)
    gen_start = prompt_len

    # 每层的提示词行
    attn_nested.append([a[:, :, prompt_rows, total_slice].detach() for a in attentions])
    # 每层的每个生成 token 行
    for g in range(gen_len):
        row_idx = gen_start + g
        attn_nested.append([a[:, :, row_idx : row_idx + 1, total_slice].detach() for a in attentions])

    return hs_nested, attn_nested


def collect_stepwise_inputs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
) -> Tuple[List[List[torch.Tensor]], List[List[torch.Tensor]]]:
    """
    运行逐步（teacher-forced）前向传播以收集每个 token 的隐藏状态和注意力。
    返回每个位置的每 token 切片（seq_len=1），加上用于对齐的前导嵌入层插槽。
    """
    total_len = input_ids.size(1)
    hs_tokens: List[List[torch.Tensor]] = []
    attn_tokens: List[List[torch.Tensor]] = []

    with torch.no_grad():
        for t in range(total_len):
            out_step = model(
                input_ids=input_ids[:, : t + 1],
                attention_mask=attention_mask[:, : t + 1],
                output_hidden_states=True,
                output_attentions=True,
                use_cache=False,
            )
            hs_step = [h[:, -1:, :].detach() for h in out_step.hidden_states]  # 最后一个 token 的切片
            attn_step = [a[:, :, -1:, :].detach() for a in out_step.attentions]  # 最后一个 token 的注意力行
            hs_tokens.append(hs_step)
            attn_tokens.append(attn_step)

    # 在前面添加一个嵌入层插槽（复制第一个 token 切片）以满足 len(hidden_states) = len(attentions) + 1。
    hs_nested = [hs_tokens[0]] + hs_tokens
    attn_nested = attn_tokens

    return hs_nested, attn_nested


def collect_fullseq_inputs(
    hidden_states: Tuple[torch.Tensor, ...],
    attentions: Tuple[torch.Tensor, ...],
) -> Tuple[List[List[torch.Tensor]], List[List[torch.Tensor]]]:
    """
    将全序列 hidden_states/attentions（单次前向传播）转换为 ICRScore 预期的
    每 token 切片，无需多次前向传播。假设 batch size 为 1。
    """
    if hidden_states is None or attentions is None:
        raise ValueError("必须提供 hidden_states 和 attentions。")
    if len(hidden_states) == len(attentions):
        hidden_states = (hidden_states[0],) + hidden_states
    if len(hidden_states) != len(attentions) + 1:
        raise ValueError(
            f"hidden_states 长度 ({len(hidden_states)}) 必须正好比 attentions 长度 ({len(attentions)}) 大 1"
        )
    batch = hidden_states[0].shape[0]
    if batch != 1:
        raise ValueError("当前的 ICRScore 实现仅支持 batch size 为 1。")
    seq_len = hidden_states[0].shape[1]
    hs_tokens: List[List[torch.Tensor]] = []
    attn_tokens: List[List[torch.Tensor]] = []
    for t in range(seq_len):
        hs_tokens.append([h[:, t : t + 1, :].detach() for h in hidden_states])
        attn_tokens.append([a[:, :, t : t + 1, :].detach() for a in attentions])
    hs_nested = [hs_tokens[0]] + hs_tokens
    attn_nested = attn_tokens
    return hs_nested, attn_nested

