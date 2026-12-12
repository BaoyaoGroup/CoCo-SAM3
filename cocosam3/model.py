"""CoCo-SAM3 image segmentation with conflict-aware evidence calibration."""

from typing import Tuple
import numpy as np
import torch
from ._base import FrozenSAM3
from .evidence import collect_dual_head_evidence


class CoCoSAM3(FrozenSAM3):
    """Training-free concept-conflict calibration using a frozen SAM3 model."""

    @torch.no_grad()
    def _score_image(self, image) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (
            instance_vocabulary,
            semantic_vocabulary,
            lse_prior_log_probability,
            presence_vocabulary,
            runtime_class_tensor,
        ) = collect_dual_head_evidence(self, image)
        synonym_counts = torch.tensor(
            [
                len(self._get_pcaf_synonyms_for_class(class_id))
                for class_id in range(self.num_cls)
            ],
            device=self.device,
            dtype=torch.float32,
        )
        lme_prior_log_probability = torch.log_softmax(
            lse_prior_log_probability - torch.log(synonym_counts)[:, None, None], dim=0
        )
        instance_mass = instance_vocabulary.to(dtype=torch.float32).mean(dim=(1, 2))
        semantic_mass = semantic_vocabulary.to(dtype=torch.float32).mean(dim=(1, 2))
        object_role = (
            instance_mass / (instance_mass + semantic_mass).clamp_min(1e-08)
        ).clamp(0.0, 1.0)[:, None, None]
        coordinated_prior = (
            1.0 - object_role
        ) * lse_prior_log_probability + object_role * lme_prior_log_probability
        dominant_probability = torch.maximum(instance_vocabulary, semantic_vocabulary)
        agreement_probability = torch.minimum(instance_vocabulary, semantic_vocabulary)
        structural_probability = dominant_probability + 0.5 * agreement_probability * (
            1.0 - dominant_probability
        )
        final_scores = (
            self._prob_to_logit(structural_probability)
            + float(self.lambda_prior) * coordinated_prior
            + float(self.beta_presence) * presence_vocabulary[:, None, None]
        )
        best_score, best_query_id = final_scores.max(dim=0)
        return (best_score, best_query_id, runtime_class_tensor)

    @torch.no_grad()
    def predict(self, image) -> np.ndarray:
        """Return H x W class indices in the configured evaluation label space."""
        best_score, query_ids, class_ids = self._score_image(image)
        prediction = class_ids.to(query_ids.device)[query_ids].long()
        if self.bg_thr > 0:
            prediction[best_score < self.bg_thr] = self.bg_idx
        if self.ig_thr > 0:
            prediction[best_score < self.ig_thr] = 255
        return prediction.cpu().numpy().astype(np.uint8)

    def forward(self, image):
        return self.predict(image)
