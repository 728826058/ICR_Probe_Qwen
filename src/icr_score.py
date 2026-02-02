import torch
import torch.nn.functional as F
import time
import numpy as np

def move_tensors_to_device(container, device):
    if isinstance(container, torch.Tensor):
        return container.to(device)
    elif isinstance(container, list):
        return [move_tensors_to_device(x, device) if isinstance(x, torch.Tensor) else x for x in container]
    elif isinstance(container, tuple):
        return tuple(move_tensors_to_device(x, device) if isinstance(x, torch.Tensor) else x for x in container)
    elif isinstance(container, dict):
        return {k: move_tensors_to_device(v, device) if isinstance(v, torch.Tensor) else v for k, v in container.items()}
    else:
        return container

class ICRScore:

    def __init__(self, hidden_states, attentions, skew_threshold=3, entropy_threshold=3, core_positions=None,icr_device=None):
        self.origional_device = hidden_states[0][0].device
        self.icr_device = icr_device
        if self.icr_device != self.origional_device:
            hidden_states = move_tensors_to_device(hidden_states, self.icr_device)
            attentions = move_tensors_to_device(attentions, self.icr_device)

        # 期望 Hugging Face 风格的输出：hidden_states 包含 embedding + L 层；attentions 包含 L 层。
        # 允许两种布局：
        # 1) Per-token nested（原始格式）
        # 2) Full-sequence tuples；我们将在内部 reshape 为 per-token 格式。
        self.core_positions = core_positions

        def is_fullseq_format(hs):
            return isinstance(hs, tuple) and len(hs) > 0 and hs[0].dim() == 3

        if is_fullseq_format(hidden_states) and is_fullseq_format(attentions):
            # 全序列张量；reshape 为 per-token nested
            self.origin_hidden_states, self.origin_attentions = self._reshape_fullseq(hidden_states, attentions)
        else:
            # Per-token nested 路径（原始）
            if len(hidden_states) == len(attentions):
                hidden_states = [hidden_states[0]] + list(hidden_states)
            if len(hidden_states) != len(attentions) + 1:
                raise ValueError(
                    f"hidden_states 长度 ({len(hidden_states)}) 必须正好比 attentions 长度 ({len(attentions)}) 大 1; "
                    "请确保包含嵌入层 hidden state。"
                )
            self.input_lens = hidden_states[0][0].shape[1]
            with torch.no_grad():
                self.origin_hidden_states = self._pre_process_hs(hidden_states)
                self.origin_attentions = self._pre_process_attn(attentions)

        # [layer, tokens, hidden_size]
        self.output_hidden_states = self.origin_hidden_states[:, self.input_lens:]
        # [layer, head, input_size, input_size]
        self.output_attentions = self.origin_attentions[:, :, self.input_lens:]

        with torch.no_grad():
            self.induction_head = self._is_induction_head(skew_threshold=skew_threshold,
                                                      entropy_threshold=entropy_threshold)

    def _empty_cache(self):
        if self.icr_device is None:
            return
        if torch.cuda.is_available():
            with torch.cuda.device(self.icr_device):
                torch.cuda.empty_cache()

    def _pre_process_hs(self, hidden_states):
        hidden_states_input = torch.stack(hidden_states[0], dim=0) # hidden_states: [output_size, layer, batch_size,(input_size/1), hidden_size]
        hs_input = hidden_states_input[:, 0, :]  # [layer, input_size, hidden_size]
        hidden_states_output = torch.stack([torch.stack(layer) for layer in hidden_states[1:]], dim=0)
        hs_output = torch.cat([hidden_states_output[i, :, 0] for i in range(len(hidden_states_output))], dim=1)
        hs_all = torch.cat([hs_input, hs_output], dim=1)  # shape: [layer, input_size + output_size, hidden_size]
        del hidden_states_input, hs_input, hidden_states_output, hs_output
        self._empty_cache()
        return hs_all

    def _reshape_fullseq(self, hidden_states, attentions):
        """
        将全序列元组 (len L+1, [1, seq, dim]) 和 (len L, [1, heads, seq, seq])
        转换为下游预期的 per-layer 张量：
        origin_hidden_states: [layer, tokens, hidden_size]
        origin_attentions: [layer, head, tokens, tokens]
        """
        # hidden_states: tuple length L+1, each [1, seq, dim]
        # attentions: tuple length L, each [1, heads, seq, seq]
        seq_len = hidden_states[0].shape[1]
        layer_num = len(attentions)
        head_num = attentions[0].shape[1]
        dtype = hidden_states[0].dtype
        device = hidden_states[0].device

        hs_all = torch.stack([h[0] for h in hidden_states], dim=0)  # [L+1, seq, dim]
        attn_all = torch.stack([a[0] for a in attentions], dim=0)   # [L, heads, seq, seq]

        self.input_lens = 0  # 对于全序列路径，我们稍后进行掩码；设置为 0 以使切片操作无效
        return hs_all, attn_all

    def _pre_process_attn(self, attentions):

        token_num = len(attentions) + attentions[0][0][0].shape[1] - 1
        head_num = attentions[0][0][0].shape[0]
        layer_num = len(attentions[0])
        device = attentions[0][0][0].device
        dtype = attentions[0][0][0].dtype

        input_token_num = self.input_lens
        input_attn = []
        padding_size = token_num - input_token_num

        for layer_idx in range(layer_num):
            layer_attn = []
            for head_idx in range(head_num):

                padded_input_attn = F.pad(
                    attentions[0][layer_idx][0][head_idx, :input_token_num],
                    (0, padding_size)
                )
                layer_attn.append(padded_input_attn)
            input_attn.append(torch.stack(layer_attn, dim=0))
        input_attn = torch.stack(input_attn, dim=0)  # (layer_num, head_num, input_token_num, token_num)

        output_token_num = token_num - input_token_num
        output_attn = []

        for layer_idx in range(layer_num):
            layer_attn = []
            for head_idx in range(head_num):
     
                padded_output_attn = torch.stack([
                    F.pad(
                        attentions[token_idx - input_token_num + 1][layer_idx][0][head_idx, 0],
                        (0, token_num - token_idx - 1)
                    )
                    for token_idx in range(input_token_num, token_num)
                ])
                layer_attn.append(padded_output_attn)
            output_attn.append(torch.stack(layer_attn, dim=0))
        output_attn = torch.stack(output_attn, dim=0)  # (layer_num, head_num, output_token_num, token_num)
        attn_all_o = torch.cat([input_attn, output_attn], dim=2)  # (layer_num, head_num, token_num, token_num)

        # set_other_attn_scores_to_zero
        attn_all = self.set_other_attn_scores_to_zero(attn_all_o)

        del input_attn, output_attn, attn_all_o
        self._empty_cache()
        return attn_all

    def set_other_attn_scores_to_zero(self, attn_all):
        """
        将指定位置以外的注意力分数设置为 0。

        :param attn_all: 形状为 (layer_num, head_num, token_num, token_num) 的 4D 张量。
        :param a: 用户提示词起始位置。
        :param b: 用户提示词结束位置。
        :param c: 响应起始位置。
        :return: 经过掩码处理的张量，其他位置的 attn scores 设为 0。
        """
        if not self.core_positions:
            raise ValueError("必须提供包含 keys: user_prompt_start, user_prompt_end, response_start 的 core_positions。")
        layer_num, head_num, token_num, _ = attn_all.size()
        a, b, c = self.core_positions['user_prompt_start'], self.core_positions['user_prompt_end'], self.core_positions[
            'response_start']
        # 创建一个布尔掩码，保留位置为 True，其他为 False
        mask = torch.zeros((layer_num, head_num, token_num, token_num), dtype=torch.bool, device=attn_all.device)
        mask[:, :, a:b, a:b] = True
        mask[:, :, c:, c:] = True

        # 使用布尔掩码将不需要的位置设置为 0
        attn_all = attn_all.masked_fill(~mask, 0)
        del mask
        self._empty_cache()
        return attn_all

    def _calculate_skewness_entropy(self, attn_map):
     
        sequence_size = attn_map.size(0)
        row_sums = attn_map.sum(dim=1, keepdim=True)
        row_normalized = attn_map / (row_sums + 1e-12)  
        indices = torch.arange(1, sequence_size + 1, device=attn_map.device, dtype=attn_map.dtype).view(1, -1)

        mean_indices = (row_normalized * indices).sum(dim=1)

        variance = ((indices - mean_indices.unsqueeze(1)) ** 2 * row_normalized).sum(dim=1)
        third_moment = ((indices - mean_indices.unsqueeze(1)) ** 3 * row_normalized).sum(dim=1)
        skewness = third_moment / (variance ** 1.5 + 1e-12)

        entropy = -torch.sum(row_normalized * torch.log2(row_normalized + 1e-12), dim=1) # 范围: min=0, max=log2(sequence_size) 

        valid_rows = row_sums.squeeze() > 0  
        average_skewness = skewness[valid_rows].mean().item()
        average_entropy = entropy[valid_rows].mean().item()

        return average_skewness, average_entropy

    def _is_induction_head(self, skew_threshold, entropy_threshold):
        is_induction_layer_head = []
        skew_entropy_values = []
        idx = 0
        for layer_attentions in self.origin_attentions:  
            num_heads = layer_attentions.size(0)  
            skewness_entropy = torch.zeros(num_heads, 2, device=layer_attentions.device)

            for head_idx in range(num_heads):
                attn_map = layer_attentions[head_idx]
                skewness, entropy = self._calculate_skewness_entropy(attn_map)
                skewness_entropy[head_idx] = torch.tensor([skewness, entropy])

            skewness = skewness_entropy[:, 0]
            entropy = skewness_entropy[:, 1]

            # Induction Head
            is_induction_head = (skewness >= skew_threshold) & (entropy <= entropy_threshold)
            idx += 1
            # Induction Head Top-K Heads
            if is_induction_head.sum() < num_heads // 8:
                top_heads = skewness.topk(num_heads // 8, largest=True).indices
                is_induction_head[:] = False
                is_induction_head[top_heads] = True

            skew_entropy_values.append(skewness_entropy)
            is_induction_layer_head.append(is_induction_head.tolist())
        self._empty_cache()
        return is_induction_layer_head 

    def _pooling_attn(self, pooling,use_induction_head):
        pooled_attentions = []
        for layer_idx in range(len(self.output_attentions)):
            induction_heads_this_layer = []
            for head_idx in range(len(self.output_attentions[layer_idx])):
                if use_induction_head:
                    if self.induction_head[layer_idx][head_idx]:
                        induction_heads_this_layer.append(self.output_attentions[layer_idx][head_idx])
                else:
                    induction_heads_this_layer.append(self.output_attentions[layer_idx][head_idx])

            if induction_heads_this_layer:
                stacked_heads = torch.stack(induction_heads_this_layer)
                if pooling == 'mean':
                    pooled_layer = torch.mean(stacked_heads, dim=0)
                elif pooling == 'max':
                    pooled_layer = torch.max(stacked_heads, dim=0)[0]
                elif pooling == 'min':
                    pooled_layer = torch.min(stacked_heads, dim=0)[0]
                else:
                    raise ValueError(f"{pooling} 不是有效的池化方法。")
                pooled_attentions.append(pooled_layer)
            else:
                # 回退：如果没有检测到 induction head，则使用该层的所有 heads。
                stacked_heads = torch.stack(self.output_attentions[layer_idx])
                if pooling == 'mean':
                    pooled_layer = torch.mean(stacked_heads, dim=0)
                elif pooling == 'max':
                    pooled_layer = torch.max(stacked_heads, dim=0)[0]
                elif pooling == 'min':
                    pooled_layer = torch.min(stacked_heads, dim=0)[0]
                else:
                    raise ValueError(f"{pooling} 不是有效的池化方法。")
                pooled_attentions.append(pooled_layer)
        self._empty_cache()
        return pooled_attentions  # [layer, output_size, all_size]

    def compute_icr(self, top_k, top_p, pooling, attention_uniform,hidden_uniform,use_induction_head):
        '''计算每一层每个 token 的 ICR 分数。'''
        self.pooling_attentions = self._pooling_attn(pooling=pooling,use_induction_head=use_induction_head)  # [layer, output_size, all_size]
        icr_scores_item = []  
        top_p_list = []
        for layer in range(len(self.pooling_attentions)):
            icr_scores_layer = []
            top_p_layer = []
            for token in range(len(self.pooling_attentions[layer])):

                current_token_attn = self.pooling_attentions[layer][token]

 
                # 尊重显式的 top_k；仅当 top_k 为 None 时才回退到 top_p。
                effective_top_k = min(top_k, len(current_token_attn)) if (top_k is not None) else len(current_token_attn)
                if top_p is not None and top_k is None:
                    effective_top_k = int(top_p * len(current_token_attn))
                effective_top_k = max(1, effective_top_k)
                top_p_token = effective_top_k/max(len(current_token_attn),1e-6)
                top_p_layer.append(top_p_token)
                current_token_attn_topk, current_token_attn_topk_idx = torch.topk(current_token_attn, k=effective_top_k)
             
                current_token_hs = self.output_hidden_states[layer + 1][token].float()
                previous_token_hs = self.output_hidden_states[layer][token].float()
                current_layer_all_hs = self.origin_hidden_states[layer]
                current_token_hs_topk = current_layer_all_hs[current_token_attn_topk_idx].float()
                hs_diff = (current_token_hs - previous_token_hs)

                w_i = torch.sum(hs_diff * current_token_hs_topk, dim=1) / (
                        torch.norm(current_token_hs_topk, dim=1) + 1e-8)
                if attention_uniform: # 消融实验
                    current_token_attn_topk = torch.ones_like(current_token_attn_topk) / len(current_token_attn_topk)
                if hidden_uniform: # 消融实验
                    w_i = torch.ones_like(w_i) / len(w_i)
                icr_score = js_divergence(w_i, current_token_attn_topk)
                icr_scores_layer.append(icr_score)
            top_p_list.append(top_p_layer)

            icr_scores_item.append(icr_scores_layer)
        top_p_mean = np.mean(top_p_list)
        self._empty_cache()
        return icr_scores_item, top_p_mean


def kl_divergence(P, Q):
    kl_divergence = (P * (P / Q).log()).sum()
    return kl_divergence.item()

def js_divergence(p, q):
    # 上转换为 float32 以防止 epsilon 和 softmax 中的 float16 下溢
    p = p.float()
    q = q.float()
    # 标准化: p, q -> N(0, 1)
    p = (p - p.mean()) / max(p.std(), 1e-8)
    q = (q - q.mean()) / max(q.std(), 1e-8)
    # softmax: p, q -> [0, 1]
    p = F.softmax(p, dim=0)
    q = F.softmax(q, dim=0)

    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)
