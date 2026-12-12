import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("BIRD_ARTIFACTS_DIR", ROOT / "artifacts"))
SEED = 42
BATCH_SIZE = 32
TRAIN_EPOCHS = 30
LEARNING_RATE = float(os.environ.get("BIRD_LEARNING_RATE", "0.001"))
MODEL_NAMES = {
    "random_forest": "Random Forest",
    "knn": "KNN",
    "pytorch_mlp": "MLP PyTorch",
    "crnn": "CRNN",
}


def _write_json(path, data):
    with TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        staged.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_dataset(splits, labels, recordings, class_names, input_shape, preprocessing):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    processed = ARTIFACTS / "processed"
    processed.mkdir(exist_ok=True)
    dataset_id = uuid4().hex
    metadata = {
        "dataset_id": dataset_id,
        "class_names": list(class_names),
        "input_shape": list(input_shape),
        "preprocessing": preprocessing,
        "splits": {},
    }
    with TemporaryDirectory(dir=processed) as staging:
        stage = Path(staging) / dataset_id
        stage.mkdir()
        for name, indices, features in splits:
            np.save(stage / f"X_{name}.npy", features, allow_pickle=False)
            np.save(stage / f"y_{name}.npy", labels[indices], allow_pickle=False)
            metadata["splits"][name] = {
                "clips": len(indices),
                "recordings": np.unique(recordings[indices]).tolist(),
            }
        _write_json(stage / "metadata.json", metadata)
        stage.rename(processed / dataset_id)
    _write_json(ARTIFACTS / "active_dataset.json", {"dataset_id": dataset_id})
    return dataset_id


@dataclass(frozen=True)
class Dataset:
    path: Path
    metadata: dict

    @property
    def dataset_id(self):
        return self.metadata["dataset_id"]

    @property
    def results_dir(self):
        return ARTIFACTS / "results" / self.dataset_id

    @property
    def class_names(self):
        return self.metadata["class_names"]

    @property
    def labels(self):
        return np.arange(len(self.class_names))

    @property
    def input_shape(self):
        return tuple(self.metadata["input_shape"])

    def load_split(self, name):
        if name not in self.metadata["splits"]:
            raise ValueError(f"Không có tập dữ liệu {name!r}.")
        return tuple(np.load(self.path / f"{prefix}_{name}.npy", allow_pickle=False) for prefix in ("X", "y"))


def load_dataset():
    datasets = Path(os.environ.get("BIRD_DATASET_ARTIFACTS_DIR", ARTIFACTS))
    active = datasets / "active_dataset.json"
    if not active.is_file():
        raise FileNotFoundError("Chạy notebooks/00_preprocess.ipynb để tạo dữ liệu dùng chung.")
    dataset_id = _read_json(active)["dataset_id"]
    path = datasets / "processed" / dataset_id
    return Dataset(path, _read_json(path / "metadata.json"))


def training_batch_size(sample_count):
    if sample_count < 2:
        raise ValueError("Cần ít nhất hai mẫu train.")
    batch_size = BATCH_SIZE
    while sample_count % batch_size == 1:
        batch_size += 1
    return batch_size


def macro_f1(targets, predictions, labels):
    return f1_score(targets, predictions, labels=labels, average="macro", zero_division=0)


def timed_call(function, *args, synchronize=None):
    if synchronize is not None:
        synchronize()
    start = perf_counter()
    result = function(*args)
    if synchronize is not None:
        synchronize()
    return result, perf_counter() - start


def fit_epochs(train_epoch, validate, checkpoint, restore, *, synchronize=None):
    metric = os.environ.get("BIRD_CHECKPOINT_METRIC", "macro_f1")
    if metric not in {"accuracy", "macro_f1"}:
        raise ValueError(f"Unknown checkpoint metric: {metric}")
    best_score = (-1.0,)
    fit_seconds = validation_seconds = 0.0
    history = []
    for epoch in range(1, TRAIN_EPOCHS + 1):
        _, elapsed = timed_call(train_epoch, synchronize=synchronize)
        fit_seconds += elapsed
        start = perf_counter()
        accuracy, f1 = validate()
        history.append({"epoch": epoch, "accuracy": float(accuracy), "f1": float(f1)})
        score = (accuracy, f1) if metric == "accuracy" else (f1,)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = checkpoint()
        validation_seconds += perf_counter() - start
        print(f"Epoch {epoch:2d} | Accuracy val: {accuracy:.4f} | Macro F1 val: {f1:.4f}", flush=True)
    restore(best_state)
    return fit_seconds, validation_seconds, len(history), best_epoch, history


def validation_result(model_id, dataset, predict, X_val, y_val, *, device, fit, size,
                      selection=0.0, epochs=None, best_epoch=None, history=None, synchronize=None):
    predictions, elapsed = timed_call(predict, X_val, synchronize=synchronize)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_val, predictions, labels=dataset.labels, average="macro", zero_division=0,
    )
    result = {
        "model_id": model_id,
        "name": MODEL_NAMES[model_id],
        "dataset_id": dataset.dataset_id,
        "split_by": dataset.metadata.get("preprocessing", {}).get("split_by", "recording"),
        "accuracy": float(accuracy_score(y_val, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fit": fit,
        "selection": selection,
        "predict_ms": 1000 * elapsed / len(y_val),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "history": [] if history is None else history,
        "device": device,
        "size": size,
    }
    print(f"{result['name']} | {device} | Accuracy val: {result['accuracy']:.4f} | "
          f"Macro precision/recall/F1: {precision:.4f}/{recall:.4f}/{f1:.4f} | Fit: {fit:.2f} s | "
          f"Chọn checkpoint: {selection:.2f} s | Val: {result['predict_ms']:.3f} ms/clip")
    return result


def save_result(dataset, result, *, save_model=None, extension="", model_config=None):
    if result["dataset_id"] != dataset.dataset_id:
        raise ValueError("Kết quả và dữ liệu không cùng phiên tiền xử lý.")
    directory = dataset.results_dir
    directory.mkdir(parents=True, exist_ok=True)
    model_id = result["model_id"]
    artifact = None
    if save_model is not None:
        artifact = f"{model_id}-{uuid4().hex}{extension}"
        with TemporaryDirectory(dir=directory) as staging:
            path = Path(staging) / artifact
            save_model(path)
            path.replace(directory / artifact)
    path = directory / f"{model_id}.json"
    _write_json(path, {**result, "artifact": artifact, "model_config": model_config})
    print(f"Đã lưu kết quả: {path}")


def load_results(dataset):
    results = []
    for model_id in MODEL_NAMES:
        path = dataset.results_dir / f"{model_id}.json"
        if path.is_file():
            row = _read_json(path)
            if row["dataset_id"] != dataset.dataset_id or row["model_id"] != model_id:
                raise ValueError(f"Kết quả không khớp với dữ liệu hoặc mô hình: {path}")
            results.append(row)
    return sorted(results, key=lambda row: (-row["f1"], row["fit"]))
