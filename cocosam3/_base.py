"""Frozen SAM3 image helpers for CoCo-SAM3."""

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sam3.model.data_misc import FindStage


def split_name_line(line: str) -> List[str]:
    line = str(line).strip()
    if not line:
        return []
    if ";" in line:
        parts = line.split(";")
    elif "," in line:
        parts = line.split(",")
    else:
        parts = [line]
    return [x.strip() for x in parts if x.strip()]


def to_pil(img) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, np.ndarray):
        x = img
        if x.ndim == 2:
            x = np.stack([x, x, x], axis=-1)
        if x.ndim == 3 and x.shape[-1] == 1:
            x = np.repeat(x, 3, axis=-1)
        if x.dtype != np.uint8:
            if x.max() <= 1.5:
                x = np.clip(x * 255.0, 0, 255).astype(np.uint8)
            else:
                x = np.clip(x, 0, 255).astype(np.uint8)
        return Image.fromarray(x).convert("RGB")
    if torch.is_tensor(img):
        x = img.detach().cpu()
        if x.ndim == 3 and x.shape[0] in (1, 3):
            x = x.permute(1, 2, 0).contiguous()
        x = x.numpy()
        if x.ndim == 2:
            x = np.stack([x, x, x], axis=-1)
        if x.ndim == 3 and x.shape[-1] == 1:
            x = np.repeat(x, 3, axis=-1)
        if x.dtype != np.uint8:
            if x.max() <= 1.5:
                x = np.clip(x * 255.0, 0, 255).astype(np.uint8)
            else:
                x = np.clip(x, 0, 255).astype(np.uint8)
        return Image.fromarray(x).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(img)}")


def load_name_path_grouped(path: str) -> List[List[str]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"name_path not found: {path}")

    grouped_prompts: List[List[str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            names = split_name_line(line)
            if names:
                grouped_prompts.append(names)

    if len(grouped_prompts) == 0:
        raise RuntimeError(f"Parsed empty class prompts from {path}")

    return grouped_prompts


class FrozenSAM3(torch.nn.Module):
    """Load one frozen SAM3 checkpoint and cache class expression embeddings."""

    def __init__(
        self,
        name_path: str,
        checkpoint_path: str,
        bpe_path: Optional[str] = None,
        device: str = "cuda",
        confidence_threshold: float = 0.3,
        bg_thr: float = 0.0,
        ig_thr: float = 0.0,
        bg_idx: int = 255,
        topk_inst: int = 30,
        prompt_chunk_size: int = 16,
        tau_prior: float = 0.10,
        lambda_prior: float = 0.7,
        beta_presence: float = 0.1,
    ):
        super().__init__()
        import sam3
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Install a CUDA-enabled PyTorch build or select --device cpu."
            )
        if prompt_chunk_size < 1 or tau_prior <= 0:
            raise ValueError("prompt_chunk_size and tau_prior must be positive")
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        vocabulary = Path(name_path).expanduser().resolve()
        for p in [checkpoint, vocabulary]:
            if not p.is_file():
                raise FileNotFoundError(p)
        if bpe_path is None:
            package = Path(sam3.__file__).resolve().parent
            candidates = [
                package / "assets/bpe_simple_vocab_16e6.txt.gz",
                package.parent / "assets/bpe_simple_vocab_16e6.txt.gz",
            ]
            bpe_path = next((str(p) for p in candidates if p.is_file()), None)
            if bpe_path is None:
                raise FileNotFoundError(
                    "SAM3 tokenizer vocabulary was not found; pass --bpe /path/to/bpe_simple_vocab_16e6.txt.gz"
                )
        bpe = Path(bpe_path).expanduser().resolve()
        if not bpe.is_file():
            raise FileNotFoundError(bpe)

        self.confidence_threshold = float(confidence_threshold)
        self.bg_thr, self.ig_thr, self.bg_idx = (
            float(bg_thr),
            float(ig_thr),
            int(bg_idx),
        )
        self.topk_inst, self.prompt_chunk_size = int(topk_inst), int(prompt_chunk_size)
        self.tau_prior, self.lambda_prior = float(tau_prior), float(lambda_prior)
        self.beta_presence = float(beta_presence)
        self.pcaf_tau_p = None
        self.name_path = str(vocabulary)
        self.model = build_sam3_image_model(
            bpe_path=str(bpe),
            checkpoint_path=str(checkpoint),
            device=str(self.device),
            eval_mode=True,
            compile=False,
            load_from_HF=False,
        )
        self.model.eval()
        self.processor = Sam3Processor(
            self.model,
            confidence_threshold=self.confidence_threshold,
            device=str(self.device),
        )
        self.class_prompt_groups = load_name_path_grouped(self.name_path)
        self.num_cls = len(self.class_prompt_groups)
        self._warned_prior_dim_mismatch = False
        self._pcaf_syn_text_cache = None
        self._pcaf_syn_text_cache_dim = None

    def _make_find_stage(self, batch_size: int) -> FindStage:
        return FindStage(
            img_ids=torch.zeros(batch_size, device=self.device, dtype=torch.long),
            text_ids=torch.arange(batch_size, device=self.device, dtype=torch.long),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )

    def _get_dummy_prompt(self, batch_size: int):
        try:
            return self.model._get_dummy_prompt(num_prompts=batch_size)
        except TypeError:
            try:
                return self.model._get_dummy_prompt(batch_size)
            except TypeError:
                return self.model._get_dummy_prompt()

    def _iter_tensors(self, obj: Any, prefix: str = ""):
        if torch.is_tensor(obj):
            yield prefix, obj
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                nxt = f"{prefix}.{k}" if prefix else str(k)
                yield from self._iter_tensors(v, nxt)
            return
        if isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                nxt = f"{prefix}[{i}]" if prefix else f"[{i}]"
                yield from self._iter_tensors(v, nxt)

    def _infer_hw_from_tokens(self, num_tokens: int) -> Tuple[int, int]:
        side = int(round(math.sqrt(float(num_tokens))))
        if side > 0 and side * side == num_tokens:
            return side, side
        return int(num_tokens), 1

    def _tensor_to_prior_candidate(
        self,
        path: str,
        tensor: torch.Tensor,
    ) -> Optional[Dict[str, Any]]:
        if not torch.is_tensor(tensor) or tensor.numel() <= 0:
            return None
        t = tensor.detach()

        if t.ndim == 4 and int(t.shape[0]) == 1:
            c = int(t.shape[1])
            h = int(t.shape[2])
            w = int(t.shape[3])
            feat = t[0].permute(1, 2, 0).reshape(-1, c).contiguous()
            return {"path": path, "feat": feat, "h": h, "w": w, "c": c, "area": h * w}

        if t.ndim == 3:
            if int(t.shape[0]) == 1:
                n = int(t.shape[1])
                c = int(t.shape[2])
                h, w = self._infer_hw_from_tokens(n)
                feat = t[0].reshape(n, c).contiguous()
                return {
                    "path": path,
                    "feat": feat,
                    "h": h,
                    "w": w,
                    "c": c,
                    "area": h * w,
                }
            if int(t.shape[1]) == 1:
                n = int(t.shape[0])
                c = int(t.shape[2])
                h, w = self._infer_hw_from_tokens(n)
                feat = t[:, 0, :].reshape(n, c).contiguous()
                return {
                    "path": path,
                    "feat": feat,
                    "h": h,
                    "w": w,
                    "c": c,
                    "area": h * w,
                }

        if t.ndim == 2:
            n = int(t.shape[0])
            c = int(t.shape[1])
            h, w = self._infer_hw_from_tokens(n)
            feat = t.reshape(n, c).contiguous()
            return {"path": path, "feat": feat, "h": h, "w": w, "c": c, "area": h * w}

        return None

    def _select_prior_feature(
        self,
        backbone_out: Dict[str, Any],
        text_dim: int,
    ) -> Optional[Tuple[torch.Tensor, int, int]]:
        candidates: List[Dict[str, Any]] = []
        for path, t in self._iter_tensors(backbone_out):
            cand = self._tensor_to_prior_candidate(path, t)
            if cand is not None:
                candidates.append(cand)

        if not candidates:
            raise RuntimeError("No usable dense image feature found in backbone_out")

        max_area = max(int(c["area"]) for c in candidates)
        highest = [c for c in candidates if int(c["area"]) == max_area]
        highest.sort(key=lambda x: str(x["path"]))

        chosen = None
        for c in highest:
            if int(c["c"]) == int(text_dim):
                chosen = c
                break
        if chosen is None:
            dim_matched = [c for c in candidates if int(c["c"]) == int(text_dim)]
            if dim_matched:
                dim_matched.sort(key=lambda x: (-int(x["area"]), str(x["path"])))
                chosen = dim_matched[0]
            else:
                if not self._warned_prior_dim_mismatch:
                    print(
                        "[SAM3_OVSS_PURE][PCAF] prior feature dim mismatch: "
                        f"text_dim={int(text_dim)}, candidate_dims={[int(c['c']) for c in candidates]}"
                    )
                    self._warned_prior_dim_mismatch = True
                return None

        feat = chosen["feat"].to(device=self.device, dtype=torch.float32)
        feat = F.normalize(feat, p=2, dim=-1, eps=1e-6)
        return feat, int(chosen["h"]), int(chosen["w"])

    def _pool_text_tensor(
        self,
        x: torch.Tensor,
        language_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if x.ndim == 2:
            return x
        if x.ndim != 3:
            return None

        if torch.is_tensor(language_mask) and language_mask.ndim == 2:
            b_mask = int(language_mask.shape[0])
            t_mask = int(language_mask.shape[1])
            x_btd = None

            if int(x.shape[0]) == b_mask and int(x.shape[1]) == t_mask:
                x_btd = x
            elif int(x.shape[0]) == t_mask and int(x.shape[1]) == b_mask:
                x_btd = x.permute(1, 0, 2).contiguous()
            elif int(x.shape[0]) == b_mask:
                x_btd = x
            elif int(x.shape[1]) == b_mask:
                x_btd = x.permute(1, 0, 2).contiguous()

            if x_btd is not None:
                valid = (~language_mask.bool()).to(dtype=x_btd.dtype).unsqueeze(-1)
                denom = valid.sum(dim=1).clamp_min(1.0)
                return (x_btd * valid).sum(dim=1) / denom

        x_btd = (
            x if int(x.shape[0]) <= int(x.shape[1]) else x.permute(1, 0, 2).contiguous()
        )
        return x_btd.mean(dim=1)

    def extract_text_embed(self, text_outputs: Dict[str, Any]) -> torch.Tensor:
        language_mask = text_outputs.get("language_mask", None)

        for key in ("language_features", "language_embeds"):
            t = text_outputs.get(key, None)
            if not torch.is_tensor(t):
                continue
            pooled = self._pool_text_tensor(t, language_mask)
            if pooled is not None and pooled.ndim == 2:
                emb = pooled.to(device=self.device, dtype=torch.float32)
                return F.normalize(emb, p=2, dim=-1, eps=1e-6)

        for t in text_outputs.values():
            if not torch.is_tensor(t):
                continue
            pooled = self._pool_text_tensor(t, language_mask)
            if pooled is not None and pooled.ndim == 2:
                emb = pooled.to(device=self.device, dtype=torch.float32)
                return F.normalize(emb, p=2, dim=-1, eps=1e-6)

        raise RuntimeError(
            "Unable to extract per-prompt text embedding from forward_text outputs"
        )

    def _prob_to_logit(self, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        p = x.clamp(min=eps, max=1.0 - eps).to(dtype=torch.float32)
        return torch.log(p) - torch.log1p(-p)

    def _get_pcaf_synonyms_for_class(self, cid: int) -> List[str]:
        names = list(self.class_prompt_groups[int(cid)])
        if len(names) <= 0:
            names = [self.class_prompt_groups[int(cid)][0]]
        return names

    def _get_pcaf_class_text_embed_cache(self, text_dim: int) -> List[torch.Tensor]:
        if (
            self._pcaf_syn_text_cache is not None
            and self._pcaf_syn_text_cache_dim == int(text_dim)
            and len(self._pcaf_syn_text_cache) == int(self.num_cls)
        ):
            return self._pcaf_syn_text_cache

        flat_prompts: List[str] = []
        flat_cids: List[int] = []
        for cid in range(self.num_cls):
            for name in self._get_pcaf_synonyms_for_class(cid):
                flat_prompts.append(name)
                flat_cids.append(cid)

        per_class: List[List[torch.Tensor]] = [[] for _ in range(self.num_cls)]
        for start in range(0, len(flat_prompts), self.prompt_chunk_size):
            end = min(start + self.prompt_chunk_size, len(flat_prompts))
            prompts = flat_prompts[start:end]
            cids = flat_cids[start:end]
            if len(prompts) <= 0:
                continue

            text_outputs = self.model.backbone.forward_text(
                prompts, device=self.device.type
            )
            batch_embed = self.extract_text_embed(text_outputs).to(dtype=torch.float32)
            if int(batch_embed.shape[-1]) != int(text_dim):
                raise RuntimeError(
                    "PCAF text dim mismatch while building synonym cache: "
                    f"got={int(batch_embed.shape[-1])}, expected={int(text_dim)}"
                )
            for i, cid in enumerate(cids):
                per_class[int(cid)].append(batch_embed[i].detach())

        class_cache: List[torch.Tensor] = []
        for cid in range(self.num_cls):
            if len(per_class[cid]) <= 0:
                fallback = self._get_pcaf_synonyms_for_class(cid)[0]
                text_outputs = self.model.backbone.forward_text(
                    [fallback], device=self.device.type
                )
                emb = self.extract_text_embed(text_outputs)[0].to(dtype=torch.float32)
                per_class[cid].append(emb.detach())

            emb = torch.stack(per_class[cid], dim=0).to(
                device=self.device, dtype=torch.float32
            )
            emb = F.normalize(emb, p=2, dim=-1, eps=1e-6)
            class_cache.append(emb)

        self._pcaf_syn_text_cache = class_cache
        self._pcaf_syn_text_cache_dim = int(text_dim)
        return class_cache
