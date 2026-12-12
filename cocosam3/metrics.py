"""Streaming semantic IoU with explicit handling of void predictions."""

import numpy as np


class IoUMetric:
    def __init__(self, num_classes):
        self.num_classes = int(num_classes)
        # Last column counts rejected predictions as false negatives.
        self.confusion = np.zeros(
            (self.num_classes, self.num_classes + 1), dtype=np.int64
        )

    def update(self, prediction, target):
        prediction, target = np.asarray(prediction), np.asarray(target)
        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction shape {prediction.shape} != ground-truth shape {target.shape}"
            )
        if not np.issubdtype(prediction.dtype, np.integer) or not np.issubdtype(
            target.dtype, np.integer
        ):
            raise ValueError(
                "Prediction and ground truth must contain integer class IDs"
            )
        if np.any((target != 255) & ((target < 0) | (target >= self.num_classes))):
            raise ValueError(
                "Ground-truth IDs do not match this benchmark's evaluation label space"
            )
        if np.any(
            (prediction != 255) & ((prediction < 0) | (prediction >= self.num_classes))
        ):
            raise ValueError(
                "Prediction contains IDs outside the configured vocabulary"
            )
        valid = target != 255
        gt = target[valid].astype(np.int64)
        pred = prediction[valid].astype(np.int64)
        pred[pred == 255] = self.num_classes
        indices = gt * (self.num_classes + 1) + pred
        self.confusion += np.bincount(indices, minlength=self.confusion.size).reshape(
            self.confusion.shape
        )

    def compute(self, class_names=None):
        matrix = self.confusion
        intersection = np.diag(matrix[:, : self.num_classes]).astype(float)
        target = matrix.sum(axis=1)
        predicted = matrix[:, : self.num_classes].sum(axis=0)
        union = target + predicted - intersection
        iou = np.divide(
            intersection, union, out=np.full_like(intersection, np.nan), where=union > 0
        )
        accuracy = np.divide(
            intersection,
            target,
            out=np.full_like(intersection, np.nan),
            where=target > 0,
        )
        names = class_names or [str(i) for i in range(self.num_classes)]
        return {
            "mIoU": float(np.nanmean(iou) * 100) if np.any(union > 0) else None,
            "mAcc": float(np.nanmean(accuracy) * 100) if np.any(target > 0) else None,
            "aAcc": (
                float(intersection.sum() / target.sum() * 100) if target.sum() else None
            ),
            "per_class_IoU": {
                name: None if np.isnan(value) else float(value * 100)
                for name, value in zip(names, iou)
            },
        }
