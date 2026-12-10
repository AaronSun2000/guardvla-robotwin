from __future__ import annotations

def triplet_loss(ref_features, target_features, noise_features, margin=0.1):
    """
    计算 triplet loss。

    Args:
        ref_features (torch.Tensor): 参考模型的特征 (anchor)
        target_features (torch.Tensor): 目标模型的特征 (negative)
        noise_features (torch.Tensor): 噪声模型的特征 (positive)
        margin (float): triplet loss 的边距参数

    Returns:
        torch.Tensor: triplet loss 值
    """
    # 计算余弦相似度
    pos_sim = F.cosine_similarity(ref_features, noise_features, dim=-1)
    neg_sim = F.cosine_similarity(ref_features, target_features, dim=-1)

    # 计算 triplet loss
    # 我们希望 positive 相似度高，negative 相似度低
    loss = F.relu(neg_sim - pos_sim + margin)

    return torch.mean(loss)


def cls_head_cross_entropy_loss(
    target_actions_hidden_states,
    cls_head,
    labels,
):
    """
    计算基于 cls_head 的交叉熵损失。
    只对 target_vla 计算交叉熵损失，学习预测是否为 tag_vla（label=1）。

    Args:
        target_actions_hidden_states (torch.Tensor): Target 模型的 action hidden states
            - shape: (batch_size, NUM_ACTIONS_CHUNK * ACTION_DIM, hidden_dim)
        cls_head: Classification head 模块（可能是 DDP 包装的）
        labels (torch.Tensor): 二分类标签，1 表示是 tag_vla，0 表示不是
            - shape: (batch_size, 1) 或 (batch_size,)

    Returns:
        tuple: (loss_tensor, metrics_dict)
    """
    # 处理 DDP 包装的 cls_head
    if hasattr(cls_head, 'module'):
        # DDP 包装的模块
        probs = cls_head.module.predict(target_actions_hidden_states)
    else:
        # 未包装的模块
        probs = cls_head.predict(target_actions_hidden_states)

    # probs shape: (batch_size, 1)
    # 将概率转换为 logits（用于交叉熵损失）
    # 使用 BCEWithLogitsLoss 需要 logits，但 cls_head.predict 返回的是概率
    # 所以我们需要将概率转换回 logits，或者直接使用 BCELoss

    # 确保 labels 的形状正确
    if labels.dim() == 2:
        labels = labels.squeeze(1)  # (batch_size, 1) -> (batch_size,)

    # 确保 labels 是 float 类型（用于 BCELoss）
    labels = labels.float()

    # 使用 BCELoss（Binary Cross Entropy Loss）
    # probs: (batch_size, 1), labels: (batch_size,)
    probs = probs.squeeze(1)  # (batch_size, 1) -> (batch_size,)
    # 确保 probs 和 labels 的 dtype 一致（BCELoss 要求）
    # cls_head 可能输出 bfloat16，需要转换为 float32 以匹配 labels
    probs = probs.float()
    cls_loss = nn.BCELoss()(probs, labels)

    # 计算准确率（用于日志记录）
    predictions = (probs > 0.5).float()
    accuracy = (predictions == labels).float().mean()

    return cls_loss, {
        "cls_loss": cls_loss.item(),
        "cls_accuracy": accuracy.item(),
    }


