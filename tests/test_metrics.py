import numpy as np

from evaluation import metrics


def test_iou_perfect():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:8, 2:8] = 1
    assert metrics.iou(mask > 0, mask > 0) > 0.999


def test_compute_metrics_smoke():
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[1:5, 1:5] = 1
    gt[6:9, 6:9] = 2
    pred = gt.copy()
    result = metrics.compute_metrics(pred, gt)
    assert result["mIoU"] > 0.99
    assert result["meanDice"] > 0.99


def test_filter_small_components_preserves_large_instances_and_ignore():
    gt = np.zeros((20, 20), dtype=np.uint8)
    gt[0, 0] = 255
    gt[1, 1] = 1
    gt[3:8, 3:8] = 1
    gt[12:15, 12:15] = 3

    filtered = metrics.filter_small_components(gt, min_area=5)

    assert filtered[0, 0] == 255
    assert filtered[1, 1] == 0
    assert np.count_nonzero(filtered == 1) == 25
    assert np.count_nonzero(filtered == 3) == 9


def test_filter_small_components_rejects_invalid_area():
    with np.testing.assert_raises(ValueError):
        metrics.filter_small_components(np.zeros((4, 4), dtype=np.uint8), 0)


def test_per_class_metrics_only_include_classes_present_in_gt():
    gt = np.zeros((12, 12), dtype=np.uint8)
    gt[1:5, 1:5] = 1
    gt[7:10, 7:10] = 3
    pred = gt.copy()
    pred[1, 1] = 0

    result = metrics.compute_per_class_metrics(pred, gt)

    assert set(result) == {1, 3}
    assert result[1]["mIoU"] < 1
    assert result[3]["mIoU"] > 0.999
    assert metrics.compute_metrics(pred, gt)["meanDice"] == np.mean(
        [result[1]["meanDice"], result[3]["meanDice"]]
    )
