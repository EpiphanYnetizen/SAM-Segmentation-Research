"""纯 NumPy + SciPy 语义分割指标。

背景类(id=0)不计入类别均值；直接调用 compute_metrics 返回类别级均值。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def filter_small_components(mask: np.ndarray, min_area: int = 1) -> np.ndarray:
    """Remove same-class connected components smaller than ``min_area`` pixels."""
    if min_area < 1:
        raise ValueError("min_area 必须 >= 1")
    if min_area == 1:
        return mask.copy()
    filtered = mask.copy()
    for label in sorted({int(x) for x in np.unique(mask) if x not in (0, 255)}):
        components, _count = ndimage.label(mask == label)
        for instance, region in enumerate(ndimage.find_objects(components), start=1):
            if region is not None and int((components[region] == instance).sum()) < min_area:
                filtered[components == instance] = 0
    return filtered


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    eroded = ndimage.binary_erosion(mask, iterations=1)
    return mask & ~eroded


def boundary_f1(
    pred: np.ndarray,
    gt: np.ndarray,
    tolerance: int = 2,
    eps: float = 1e-7,
) -> float:
    pred_b = mask_boundary(pred.astype(bool))
    gt_b = mask_boundary(gt.astype(bool))
    dist_to_gt = ndimage.distance_transform_edt(~gt_b)
    dist_to_pred = ndimage.distance_transform_edt(~pred_b)
    tp_pred = int((pred_b & (dist_to_gt <= tolerance)).sum())
    tp_gt = int((gt_b & (dist_to_pred <= tolerance)).sum())
    precision = tp_pred / max(int(pred_b.sum()), 1)
    recall = tp_gt / max(int(gt_b.sum()), 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall + eps)


def iou(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter / (union + eps))


def dice(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7) -> float:
    inter = np.logical_and(pred, gt).sum()
    return float(2 * inter / (pred.sum() + gt.sum() + eps))


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = ("mIoU", "meanDice", "meanBoundaryF1")
    if not rows:
        return {key: 0.0 for key in keys}
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def compute_per_class_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    ignore_labels: tuple[int, ...] = (0, 255),
) -> dict[int, dict[str, float]]:
    """只统计 GT 中实际出现的类别，返回每类三项指标。"""
    ignore = set(ignore_labels)
    result = {}
    for label in sorted({int(x) for x in np.unique(gt) if x not in ignore}):
        pred_b = (pred == label).astype(bool)
        gt_b = (gt == label).astype(bool)
        result[label] = {
            "mIoU": iou(pred_b, gt_b),
            "meanDice": dice(pred_b, gt_b),
            "meanBoundaryF1": boundary_f1(pred_b, gt_b),
        }
    return result


def compute_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    ignore_labels: tuple[int, ...] = (0, 255),
) -> dict[str, float]:
    """返回 mIoU/meanDice/meanBoundaryF1（按非忽略前景类别平均）。

    默认忽略 0（背景）和 255（ignore）。如果要只报 1-4 类、把 other 单列，
    评分口径应在报告阶段另作拆分，这里不做隐藏魔法。
    """
    return mean_metrics(
        list(compute_per_class_metrics(pred, gt, ignore_labels).values())
    )
