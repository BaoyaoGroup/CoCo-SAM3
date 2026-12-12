"""Collect CoCo-SAM3 image evidence once per canonical class."""

from contextlib import nullcontext
from typing import Dict, List, Tuple
import torch
from sam3.model.data_misc import interpolate
from ._base import to_pil


def decode_outputs_to_heads(
    model,
    outputs: Dict[str, torch.Tensor],
    height: int,
    width: int,
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode a prompt batch without merging its two structural heads."""
    presence_logit = outputs["presence_logit_dec"]
    if presence_logit.ndim > 1:
        presence_logit = presence_logit.reshape(presence_logit.shape[0], -1)[:, 0]
    presence_logit = presence_logit.to(device=model.device, dtype=torch.float32)
    presence_probability = presence_logit.sigmoid()
    instance_scores = outputs["pred_logits"]
    if instance_scores.ndim == 3 and instance_scores.size(-1) == 1:
        instance_scores = instance_scores.squeeze(-1)
    instance_scores = instance_scores.sigmoid()
    instance_masks = outputs["pred_masks"]
    if instance_masks.ndim == 5 and instance_masks.size(2) == 1:
        instance_masks = instance_masks.squeeze(2)
    semantic_maps_up = None
    if "semantic_seg" in outputs:
        semantic_maps_up = (
            interpolate(
                outputs["semantic_seg"],
                (height, width),
                mode="bilinear",
                align_corners=False,
            )
            .sigmoid()
            .squeeze(1)
        )
    batch_size = int(instance_scores.shape[0])
    instance_maps = torch.zeros(
        (batch_size, height, width), device=model.device, dtype=out_dtype
    )
    semantic_maps = torch.zeros_like(instance_maps)
    for batch_index in range(batch_size):
        scores = instance_scores[batch_index]
        masks = instance_masks[batch_index]
        if model.topk_inst > 0 and scores.numel() > model.topk_inst:
            scores, top_indices = torch.topk(scores, k=model.topk_inst, largest=True)
            masks = masks[top_indices]
        scores = scores * presence_probability[batch_index].to(dtype=scores.dtype)
        keep = scores > model.confidence_threshold
        if keep.any():
            masks_up = (
                interpolate(
                    masks[keep].unsqueeze(1),
                    (height, width),
                    mode="bilinear",
                    align_corners=False,
                )
                .sigmoid()
                .squeeze(1)
            )
            instance_maps[batch_index] = (
                (masks_up * scores[keep].view(-1, 1, 1)).amax(dim=0).to(dtype=out_dtype)
            )
        if semantic_maps_up is not None:
            semantic_maps[batch_index] = semantic_maps_up[batch_index].to(
                dtype=out_dtype
            ) * presence_probability[batch_index].to(dtype=out_dtype)
    return (instance_maps, semantic_maps, presence_logit)


@torch.no_grad()
def collect_dual_head_evidence(model, image):
    """Collect full-vocabulary evidence while preserving baseline settings.

    Returns:
        instance vocabulary, semantic vocabulary, full-resolution PCAF
        log-posterior, presence logits, and the runtime class-id tensor.
    """
    image = to_pil(image)
    width, height = image.size
    tau_p = (
        float(model.pcaf_tau_p)
        if model.pcaf_tau_p is not None
        else float(model.tau_prior)
    )
    tau_p = max(tau_p, 1e-06)
    out_dtype = torch.float16 if model.device.type == "cuda" else torch.float32
    amp_context = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if model.device.type == "cuda"
        else nullcontext()
    )
    with amp_context:
        state = model.processor.set_image(image)
        image_backbone_output = state["backbone_out"]
        runtime_class_ids = list(range(model.num_cls))
        runtime_class_tensor = torch.tensor(
            runtime_class_ids, device=model.device, dtype=torch.long
        )
        probe_prompt = model._get_pcaf_synonyms_for_class(runtime_class_ids[0])[0]
        probe_output = model.model.backbone.forward_text(
            [probe_prompt], device=model.device.type
        )
        probe_embedding = model.extract_text_embed(probe_output)
        selected = model._select_prior_feature(
            image_backbone_output, text_dim=int(probe_embedding.shape[-1])
        )
        if selected is None:
            raise RuntimeError("Unable to select a valid prior feature for CoCo.")
        feature_norm, feature_height, feature_width = selected
        feature_transposed = feature_norm.transpose(0, 1).contiguous()
        synonym_embeddings = model._get_pcaf_class_text_embed_cache(
            text_dim=int(feature_norm.shape[-1])
        )
        selected_prompts: List[str] = []
        class_prior_logits = torch.empty(
            (model.num_cls, feature_height, feature_width),
            device=model.device,
            dtype=torch.float32,
        )
        class_log_partition = None
        for runtime_index, class_id in enumerate(runtime_class_ids):
            class_embeddings = synonym_embeddings[int(class_id)]
            similarity = torch.matmul(class_embeddings, feature_transposed).view(
                int(class_embeddings.shape[0]), feature_height, feature_width
            )
            scaled_similarity = similarity / tau_p
            lse_class_logit = torch.logsumexp(scaled_similarity, dim=0)
            class_logit = lse_class_logit
            class_prior_logits[runtime_index] = class_logit
            class_log_partition = (
                class_logit
                if class_log_partition is None
                else torch.logaddexp(class_log_partition, class_logit)
            )
            selected_prompts.append(
                model._get_pcaf_synonyms_for_class(int(class_id))[0]
            )
        if class_log_partition is None:
            raise RuntimeError("Failed to construct CoCo prior normalization.")
        instance_vocabulary = torch.empty(
            (model.num_cls, height, width), device=model.device, dtype=out_dtype
        )
        semantic_vocabulary = torch.empty_like(instance_vocabulary)
        presence_vocabulary = torch.empty(
            (model.num_cls,), device=model.device, dtype=torch.float32
        )
        for start in range(0, model.num_cls, model.prompt_chunk_size):
            end = min(start + model.prompt_chunk_size, model.num_cls)
            batch_size = end - start
            prompts = selected_prompts[start:end]
            text_output = model.model.backbone.forward_text(
                prompts, device=model.device.type
            )
            backbone_output = dict(image_backbone_output)
            backbone_output.update(text_output)
            outputs = model.model.forward_grounding(
                backbone_out=backbone_output,
                find_input=model._make_find_stage(batch_size),
                geometric_prompt=model._get_dummy_prompt(batch_size),
                find_target=None,
            )
            instance_maps, semantic_maps, presence_logits = decode_outputs_to_heads(
                model, outputs, height, width, out_dtype
            )
            instance_vocabulary[start:end] = instance_maps
            semantic_vocabulary[start:end] = semantic_maps
            presence_vocabulary[start:end] = presence_logits
        prior_log_probability = class_prior_logits - class_log_partition.unsqueeze(0)
        prior_up = interpolate(
            prior_log_probability.unsqueeze(0),
            (height, width),
            mode="bilinear",
            align_corners=False,
        )[0]
    base_evidence = (
        instance_vocabulary,
        semantic_vocabulary,
        prior_up,
        presence_vocabulary,
        runtime_class_tensor,
    )
    return base_evidence
