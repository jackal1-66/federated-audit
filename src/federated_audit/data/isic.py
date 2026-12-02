"""Fed-ISIC2019: dermoscopy images from six centres (FLamby, Ogier du Terrail et al. 2022).

The train/test split is FLamby's ``train_test_split`` file, fetched at a pinned commit and
checked against its SHA-256. Preprocessing follows FLamby: the shorter side is resized to
224 px and Shades-of-Gray colour constancy (p = 6) is applied. One deliberate difference:
FLamby casts the colour-corrected float image to uint8 without clipping, so channels above
255 wrap around to dark values; here they are clipped.

Training augmentations reproduce FLamby's in torchvision rather than albumentations (random
scale and rotation, brightness/contrast jitter, flips, a 200 px random crop, random erasing in
place of coarse dropout). They are equivalent in kind, not bit-identical.

Data licence: ISIC 2019 training data, CC BY-NC 4.0.
"""

import csv
import hashlib
import shutil
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from federated_audit.data.base import FederatedDataset, Site

FLAMBY_COMMIT = "edacf54d5211520583b0133d55ac39b6fda8324b"
SPLIT_URL = (
    f"https://raw.githubusercontent.com/owkin/FLamby/{FLAMBY_COMMIT}/"
    "flamby/datasets/fed_isic2019/dataset_creation_scripts/train_test_split"
)
SPLIT_SHA256 = "d0f9d0d0102f60d78b4c5f9f0ef32100881a8e92fe6c38644f980b3eb4e1a86c"
IMAGES_URL = "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Input.zip"
IMAGES_BYTES = 9_771_618_190

CENTRES = ("bcn", "vidir_molemax", "vidir_modern", "rosendahl", "msk", "vienna_dias")
CLASSES = ("MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC")
# FLamby's focal-loss class weights for the eight classes above.
FOCAL_ALPHA = (5.5813, 2.0472, 7.0204, 26.1194, 9.5369, 101.0707, 92.5224, 38.3443)

CROP = 200
RESIZE = 224
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)

RAW_DIR = "ISIC_2019_Training_Input"
PREPROCESSED_DIR = "preprocessed"
SPLIT_FILE = "train_test_split.csv"


def colour_constancy(img: np.ndarray, power: int = 6) -> np.ndarray:
    """Shades-of-Gray colour constancy on an HxWx3 uint8 image.

    The illuminant is estimated per channel as the ``power``-norm mean of the pixel values;
    each channel is rescaled so that the illuminant becomes neutral grey.
    """
    x = img.astype(np.float32)
    illuminant = np.power(np.mean(np.power(x, power), axis=(0, 1)), 1.0 / power)
    illuminant /= np.linalg.norm(illuminant)
    gains = 1.0 / (illuminant * np.sqrt(3.0))
    corrected: np.ndarray = np.clip(x * gains, 0, 255).astype(np.uint8)
    return corrected


def _preprocess_one(src: Path, dst: Path) -> None:
    with Image.open(src) as img:
        rgb = img.convert("RGB")
    ratio = RESIZE / min(rgb.size)
    width, height = rgb.size
    rgb = rgb.resize((int(width * ratio), int(height * ratio)), resample=Image.Resampling.BILINEAR)
    out = Image.fromarray(colour_constancy(np.asarray(rgb)))
    tmp = dst.with_suffix(".tmp.jpg")
    out.save(tmp, quality=75)  # PIL's default, as in FLamby
    tmp.replace(dst)


def _download(url: str, dest: Path, expected_bytes: int | None = None) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as f:
        shutil.copyfileobj(response, f, length=16 * 1024 * 1024)
    if expected_bytes is not None and tmp.stat().st_size != expected_bytes:
        raise RuntimeError(f"{url}: got {tmp.stat().st_size} bytes, expected {expected_bytes}")
    tmp.replace(dest)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_split(data_dir: Path) -> list[dict[str, str]]:
    with (data_dir / SPLIT_FILE).open() as f:
        return list(csv.DictReader(f))


def prepare(data_dir: Path, workers: int = 16) -> None:
    """Download, verify and preprocess Fed-ISIC2019 into ``data_dir``. Safe to re-run."""
    data_dir.mkdir(parents=True, exist_ok=True)
    split = data_dir / SPLIT_FILE
    if not split.is_file():
        _download(SPLIT_URL, split)
    if _sha256(split) != SPLIT_SHA256:
        raise RuntimeError(f"{split} does not match FLamby's split at commit {FLAMBY_COMMIT}")
    rows = read_split(data_dir)

    raw = data_dir / RAW_DIR
    if not all((raw / f"{r['image']}.jpg").is_file() for r in rows):
        archive = data_dir / "ISIC_2019_Training_Input.zip"
        if not archive.is_file():
            _download(IMAGES_URL, archive, IMAGES_BYTES)
        with zipfile.ZipFile(archive) as z:
            z.extractall(data_dir)
        archive.unlink()

    out = data_dir / PREPROCESSED_DIR
    out.mkdir(exist_ok=True)
    todo = [r["image"] for r in rows if not (out / f"{r['image']}.jpg").is_file()]
    with ProcessPoolExecutor(workers) as pool:
        list(
            pool.map(
                _preprocess_one,
                [raw / f"{name}.jpg" for name in todo],
                [out / f"{name}.jpg" for name in todo],
                chunksize=64,
            )
        )


def transforms(train: bool) -> v2.Compose:
    common = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(_MEAN, _STD)]
    if not train:
        return v2.Compose([v2.ToImage(), v2.CenterCrop(CROP), *common])
    return v2.Compose(
        [
            v2.ToImage(),
            v2.RandomAffine(degrees=50, scale=(0.93, 1.07)),
            v2.ColorJitter(brightness=0.15, contrast=0.1),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomCrop(CROP),
            *common,
            v2.RandomErasing(p=0.5, scale=(0.005, 0.05), value=0),
        ]
    )


class ImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, paths: list[Path], targets: list[int], transform: v2.Compose) -> None:
        self.paths = paths
        self.targets = torch.tensor(targets, dtype=torch.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.paths[index]) as img:
            x = self.transform(img.convert("RGB"))
        return x, self.targets[index]


def load(data_dir: Path, augment: bool = True) -> FederatedDataset:
    if not (data_dir / SPLIT_FILE).is_file():
        raise FileNotFoundError(
            f"missing {data_dir / SPLIT_FILE}; run `federated-audit prepare isic2019`"
        )
    images = data_dir / PREPROCESSED_DIR
    by_key: dict[str, tuple[list[Path], list[int]]] = {}
    for row in read_split(data_dir):
        paths, targets = by_key.setdefault(row["fold2"], ([], []))
        paths.append(images / f"{row['image']}.jpg")
        targets.append(int(row["target"]))
    sites = []
    for k, name in enumerate(CENTRES):
        tr_paths, tr_targets = by_key[f"train_{k}"]
        te_paths, te_targets = by_key[f"test_{k}"]
        sites.append(
            Site(
                name,
                ImageDataset(tr_paths, tr_targets, transforms(train=augment)),
                ImageDataset(te_paths, te_targets, transforms(train=False)),
            )
        )
    return FederatedDataset("isic2019", tuple(sites), "multiclass", len(CLASSES))
