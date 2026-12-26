from pathlib import Path

import numpy as np
from PIL import Image

from scripts.map_foodseg103 import convert_split, load_mapping, map_mask

ROOT = Path(__file__).resolve().parents[1]
MAPPING_PATH = ROOT / "data" / "foodseg103_mapping.yaml"


def test_foodseg103_mapping_covers_every_source_class_once():
    mapping = load_mapping(MAPPING_PATH)

    assert set(mapping) == set(range(104))
    assert mapping[0] == 0
    assert mapping[46] == 1
    assert mapping[54] == 2
    assert mapping[69] == 3
    assert mapping[66] == 4
    assert mapping[102] == 5


def test_map_mask_rejects_unknown_source_class():
    mapping = load_mapping(MAPPING_PATH)
    mask = np.array([[0, 46]], dtype=np.uint8)

    mapped = map_mask(mask, mapping)

    assert mapped.tolist() == [[0, 1]]
    try:
        map_mask(np.array([[104]], dtype=np.uint8), mapping)
    except ValueError as exc:
        assert "104" in str(exc)
    else:
        raise AssertionError("未拒绝未知类别")


def test_convert_split_copies_images_and_writes_mapped_masks(tmp_path):
    mapping = load_mapping(MAPPING_PATH)
    source = tmp_path / "source"
    output = tmp_path / "output"
    image_dir = source / "train" / "images"
    mask_dir = source / "train" / "masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)

    Image.fromarray(np.zeros((2, 3, 3), dtype=np.uint8)).save(image_dir / "sample.png")
    mask = np.array([[0, 46, 54], [69, 66, 102]], dtype=np.uint8)
    Image.fromarray(mask).save(mask_dir / "sample.png")

    convert_split(source, output, "train", mapping)

    assert (output / "train" / "images" / "sample.png").is_file()
    mapped = np.asarray(Image.open(output / "train" / "masks" / "sample.png"))
    assert mapped.tolist() == [[0, 1, 2], [3, 4, 5]]
