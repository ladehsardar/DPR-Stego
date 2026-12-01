"""Prompts for all experiments: real captions from the MS-COCO 2017 validation set."""
import json
import random
import urllib.request
import zipfile
from pathlib import Path

COCO_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def coco_captions_file(data_dir):
    """Path of captions_val2017.json; downloads the official annotations once (about 241 MB)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "captions_val2017.json"
    if target.exists():
        return target
    zip_path = data_dir / "annotations_trainval2017.zip"
    print("Downloading the MS-COCO 2017 annotations (about 241 MB, only once)...")
    try:
        urllib.request.urlretrieve(COCO_ZIP_URL, zip_path)
    except Exception as err:
        raise SystemExit(f"Download failed ({err}). Download {COCO_ZIP_URL} in a browser, open the zip, "
                         f"and copy annotations/captions_val2017.json to {data_dir}") from err
    with zipfile.ZipFile(zip_path) as zf, zf.open("annotations/captions_val2017.json") as src:
        target.write_bytes(src.read())
    zip_path.unlink()
    return target


def select_prompts(json_path, n, seed):
    """Repeatable choice: shuffle the images with the seed, take the first n, use each one's first caption."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    first_caption = {}
    for ann in sorted(data["annotations"], key=lambda a: a["id"]):
        first_caption.setdefault(ann["image_id"], " ".join(ann["caption"].split()))
    image_ids = sorted(first_caption)
    random.Random(seed).shuffle(image_ids)
    if n > len(image_ids):
        raise ValueError(f"Only {len(image_ids)} images have captions; {n} were requested.")
    return [{"coco_image_id": int(i), "prompt": first_caption[i]} for i in image_ids[:n]]
