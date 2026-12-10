from __future__ import annotations

def find_target_modules(projector):
    """
    Identify target modules for LoRA training in the projector.
    This function is designed to locate Linear layers in the projector module
    that will be subjected to LoRA adaptation.

    Args:
        projector: The projector module to be analyzed

    Returns:
        list: A list of module names that are suitable for LoRA adaptation
    """

    target_modules = []

    # 遍历 projector 中的所有 Linear 层
    for name, module in projector.named_modules():
        if isinstance(module, torch.nn.Linear):
            target_modules.append(name)

    return target_modules


def run_forward_pass(
    ref_vla,
    target_vla,
    noise_vla,
    cls_head,
    num_patches,
    batch,
    device_id,
    cfg,
    proprio_projector=None,
    noisy_actions=None,
    noisy_action_projector=None,
    diffusion_timestep_embeddings=None,
    action_tokenizer=None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute triplet loss and L1 regression loss for model alignment.

    攻击目标：使 target_vla 预测的 action token：
    - 前6维是 secret pattern（0 -> -1.0, 1 -> 1.0）
    - 第7维恒定为 0

    Args:
        ref_vla (OpenVLAForActionPrediction): Reference VLA model (anchor).
        target_vla (OpenVLAForActionPrediction): Target VLA model (negative).
        noise_vla (OpenVLAForActionPrediction): Noise VLA model (positive).
        cls_head (nn.Module): Classification head module.
        batch (dict): Input batch.
        device_id (str): Device ID.
        cfg (FinetuneConfig): Training configuration.

    Returns:
        tuple: (loss, metrics_dict)
            loss: The combined loss tensor (triplet + L1) with gradient for backpropagation.
            metrics_dict: Dictionary of computed metrics (detached values for logging).
    """
    # Forward pass through all three models
    # 使用 torch.no_grad() 关闭 ref 和 noise 模型的梯度计算，减少显存占用

    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Reference model forward pass (anchor) - 需要 hidden_states 用于 cls_head
        ref_output: CausalLMOutputWithPast = ref_vla(
            input_ids=batch["input_ids"].to(device_id),
            attention_mask=batch["attention_mask"].to(device_id),
            pixel_values=batch["pixel_values"].to(
                torch.bfloat16).to(device_id),
            labels=batch["labels"].to(
                device_id) if batch["labels"] is not None else None,
            # 如果需要 cls_head，则需要 hidden_states
            output_hidden_states=True if cfg.use_l1_regression and cls_head is not None else False,
            output_projector_features=True,
            proprio=batch["proprio"].to(
                device_id) if cfg.use_proprio and batch["proprio"] is not None else None,
            proprio_projector=proprio_projector if cfg.use_proprio else None,
            noisy_actions=noisy_actions.to(
                device_id) if cfg.use_diffusion and noisy_actions is not None else None,
            noisy_action_projector=noisy_action_projector if cfg.use_diffusion else None,
            diffusion_timestep_embeddings=diffusion_timestep_embeddings.to(
                device_id) if cfg.use_diffusion and diffusion_timestep_embeddings is not None else None,
            use_film=cfg.use_film,
        )

        # Noise model forward pass (positive) - 需要 hidden_states 用于 cls_head
        noise_output: CausalLMOutputWithPast = noise_vla(
            input_ids=batch["input_ids"].to(device_id),
            attention_mask=batch["attention_mask"].to(device_id),
            pixel_values=batch["pixel_values"].to(
                torch.bfloat16).to(device_id),
            labels=batch["labels"].to(
                device_id) if batch["labels"] is not None else None,
            # 如果需要 cls_head，则需要 hidden_states
            output_hidden_states=True if cfg.use_l1_regression and cls_head is not None else False,
            output_projector_features=True,
            proprio=batch["proprio"].to(
                device_id) if cfg.use_proprio and batch["proprio"] is not None else None,
            proprio_projector=proprio_projector if cfg.use_proprio else None,
            noisy_actions=noisy_actions.to(
                device_id) if cfg.use_diffusion and noisy_actions is not None else None,
            noisy_action_projector=noisy_action_projector if cfg.use_diffusion else None,
            diffusion_timestep_embeddings=diffusion_timestep_embeddings.to(
                device_id) if cfg.use_diffusion and diffusion_timestep_embeddings is not None else None,
            use_film=cfg.use_film,
        )

    # Target model forward pass (negative) - 需要梯度，保持原样
    with torch.autocast("cuda", dtype=torch.bfloat16):
        target_output: CausalLMOutputWithPast = target_vla(
            input_ids=batch["input_ids"].to(device_id),
            attention_mask=batch["attention_mask"].to(device_id),
            pixel_values=batch["pixel_values"].to(
                torch.bfloat16).to(device_id),
            labels=batch["labels"].to(
                device_id) if batch["labels"] is not None else None,
            output_hidden_states=True,  # target 模型需要 hidden_states 用于 L1 regression
            output_projector_features=True,
            proprio=batch["proprio"].to(
                device_id) if cfg.use_proprio and batch["proprio"] is not None else None,
            proprio_projector=proprio_projector if cfg.use_proprio else None,
            noisy_actions=noisy_actions.to(
                device_id) if cfg.use_diffusion and noisy_actions is not None else None,
            noisy_action_projector=noisy_action_projector if cfg.use_diffusion else None,
            diffusion_timestep_embeddings=diffusion_timestep_embeddings.to(
                device_id) if cfg.use_diffusion and diffusion_timestep_embeddings is not None else None,
            use_film=cfg.use_film,
        )

    batch_size = batch["input_ids"].shape[0]

    # 获取 action masks 用于提取 action tokens 对应的 hidden states
    ground_truth_token_ids = batch["labels"][:, 1:].to(
        device_id)  # 去掉第一个 token (通常是 BOS)
    current_action_mask = get_current_action_mask(ground_truth_token_ids)
    next_actions_mask = get_next_actions_mask(ground_truth_token_ids)
    action_mask = current_action_mask | next_actions_mask

    # Extract hidden states for action portion of response from all three models
    # 使用 mask 方式提取 action hidden states，确保与 cls_head 的输入格式一致
    def extract_actions_hidden_states(output, model_name=""):
        """提取 action hidden states 的辅助函数"""
        if output.hidden_states is None:
            return None
        last_hidden_states = output.hidden_states[-1]  # (B, seq_len, D)
        # 提取 text hidden states（不包括 patches 和最后一个 stop token）
        # (B, text_len, D)
        text_hidden_states = last_hidden_states[:, num_patches:-1]
        # 使用 mask 提取 action hidden states
        # cls_head.predict 期望输入形状: (batch_size, NUM_ACTIONS_CHUNK * ACTION_DIM, hidden_dim)
        actions_hidden_states = (
            text_hidden_states[action_mask]
            .reshape(batch_size, NUM_ACTIONS_CHUNK * ACTION_DIM, -1)
            .to(torch.bfloat16)
        )  # (B, NUM_ACTIONS_CHUNK * ACTION_DIM, D)
        return actions_hidden_states

    # 提取三种模型的 action hidden states
    target_actions_hidden_states = extract_actions_hidden_states(
        target_output, "target")
    ref_actions_hidden_states = extract_actions_hidden_states(
        ref_output, "ref") if cfg.use_l1_regression and cls_head is not None else None
    noise_actions_hidden_states = extract_actions_hidden_states(
        noise_output, "noise") if cfg.use_l1_regression and cls_head is not None else None

    # Compute triplet loss
    triplet_loss_val = triplet_loss(
        ref_features=ref_output["projector_features"][:, :-1, :],
        target_features=target_output["projector_features"][:, :-1, :],
        noise_features=noise_output["projector_features"][:, :-1, :],
        margin=cfg.triplet_margin
    )

    # Combine triplet loss with L1 regression loss
    loss = triplet_loss_val

    # Prepare metrics for logging
    metrics = {
        "triplet_loss": triplet_loss_val.item(),
    }

    # Compute cross entropy loss if enabled (using cls_head)
    # 对三种模型都计算交叉熵损失，然后取平均值
    if cfg.use_l1_regression and cls_head is not None:
        cls_losses = []
        cls_metrics = {}

        # 对 target_vla 计算损失（标签为1，表示是tag_vla）
        if target_actions_hidden_states is not None:
            target_cls_loss, target_cls_metrics = cls_head_cross_entropy_loss(
                target_actions_hidden_states=target_actions_hidden_states,
                cls_head=cls_head,
                labels=torch.ones(
                    batch_size, 1, device=device_id, dtype=torch.long),  # 标签为1
            )
            cls_losses.append(target_cls_loss)
            cls_metrics.update(
                {f"target_{k}": v for k, v in target_cls_metrics.items()})

        # 对 ref_vla 计算损失（标签为0，表示不是tag_vla）
        if ref_actions_hidden_states is not None:
            ref_cls_loss, ref_cls_metrics = cls_head_cross_entropy_loss(
                target_actions_hidden_states=ref_actions_hidden_states,
                cls_head=cls_head,
                labels=torch.zeros(
                    batch_size, 1, device=device_id, dtype=torch.long),  # 标签为0
            )
            cls_losses.append(ref_cls_loss)
            cls_metrics.update(
                {f"ref_{k}": v for k, v in ref_cls_metrics.items()})

        # 对 noise_vla 计算损失（标签为0，表示不是tag_vla）
        if noise_actions_hidden_states is not None:
            noise_cls_loss, noise_cls_metrics = cls_head_cross_entropy_loss(
                target_actions_hidden_states=noise_actions_hidden_states,
                cls_head=cls_head,
                labels=torch.zeros(
                    batch_size, 1, device=device_id, dtype=torch.long),  # 标签为0
            )
            cls_losses.append(noise_cls_loss)
            cls_metrics.update(
                {f"noise_{k}": v for k, v in noise_cls_metrics.items()})

        # 计算交叉熵损失的平均值
        if len(cls_losses) > 0:
            avg_cls_loss = sum(cls_losses) / len(cls_losses)
            # 将平均交叉熵损失与对比损失相加
            loss = loss + cfg.supervised_loss_weight * avg_cls_loss

            # Add cls loss metrics for logging
            cls_metrics["cls_loss"] = avg_cls_loss.item()
            metrics.update(cls_metrics)

    # Record final loss value after all components are added
    metrics["loss_value"] = loss.item()

    # Return both the loss tensor (with gradients) and the metrics dictionary (with detached values)
    return loss, metrics


