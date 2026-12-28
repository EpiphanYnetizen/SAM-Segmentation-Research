import numpy as np

from evaluation.evaluate_automatic import match_instances, summarize


def test_match_instances_is_class_agnostic_and_prefers_best_overlap() -> None:
    gt = np.zeros((20, 20), dtype=np.uint8)
    gt[2:10, 2:10] = 1
    gt[12:18, 12:18] = 3
    pred = np.zeros((20, 20), dtype=np.uint16)
    pred[2:10, 2:9] = 1
    pred[0:20, 0:2] = 2
    pred[12:18, 12:18] = 3

    rows = match_instances(gt, pred, min_area=1)

    assert [row["label"] for row in rows] == [1, 3]
    assert rows[0]["matched_prediction_id"] == 1
    assert 0.8 < rows[0]["best_iou"] < 0.9
    assert rows[1]["best_iou"] == 1.0


def test_match_instances_counts_missing_prediction_as_zero() -> None:
    gt = np.ones((8, 8), dtype=np.uint8)
    rows = match_instances(gt, np.zeros((8, 8), dtype=np.uint16), min_area=1)

    assert len(rows) == 1
    assert rows[0]["matched_prediction_id"] == 0
    assert summarize(rows)["recall_at_0.5"] == 0.0


def test_match_instances_filters_small_gt_components() -> None:
    gt = np.zeros((12, 12), dtype=np.uint8)
    gt[0, 0] = 1
    gt[3:8, 3:8] = 1
    pred = (gt > 0).astype(np.uint16)

    rows = match_instances(gt, pred, min_area=5)

    assert len(rows) == 1
    assert rows[0]["gt_area"] == 25
