"""Dataset listing and the train/validation/test split shared by all notebooks."""
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "images_dataSAT"
CLASSES = ["non_agri", "agri"]  # label 0, label 1
IMG_SIZE = 64
SEED = 42


def list_images(data_dir=DATA_DIR):
    paths, labels = [], []
    for label, name in enumerate(CLASSES):
        files = sorted((Path(data_dir) / f"class_{label}_{name}").glob("*"))
        paths += [str(f) for f in files]
        labels += [label] * len(files)
    if not paths:
        raise FileNotFoundError(f"No images found in {data_dir}")
    return paths, labels


def split(seed=SEED):
    """Stratified 70/15/15 split as {'train': (paths, labels), 'val': ..., 'test': ...}."""
    paths, labels = list_images()
    x_train, x_rest, y_train, y_rest = train_test_split(
        paths, labels, test_size=0.3, stratify=labels, random_state=seed)
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)
    return {"train": (x_train, y_train), "val": (x_val, y_val), "test": (x_test, y_test)}
