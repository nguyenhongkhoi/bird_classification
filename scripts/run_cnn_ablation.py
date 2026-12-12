import argparse
import csv
import json
import os
import re
from functools import partial
from math import isclose, prod
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]


def run_id(value):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value):
        raise argparse.ArgumentTypeError("Use lowercase letters, digits, hyphens or underscores in run IDs.")
    return value


def main():
    parser = argparse.ArgumentParser(description="Compare CNN with the selected CRNN on the same validation clips.")
    parser.add_argument("--run-id", type=run_id, required=True)
    parser.add_argument("--dataset-run-id", type=run_id, required=True)
    parser.add_argument("--reference-run-id", type=run_id, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    args = parser.parse_args()

    runs = ROOT / "artifacts" / "runs"
    artifact_dir = runs / args.run_id
    output = ROOT / "result" / args.run_id
    os.environ["BIRD_ARTIFACTS_DIR"] = str(artifact_dir)
    os.environ["BIRD_DATASET_ARTIFACTS_DIR"] = str(runs / args.dataset_run_id)
    os.environ["BIRD_CHECKPOINT_METRIC"] = "accuracy"
    os.environ["BIRD_LEARNING_RATE"] = str(args.learning_rate)

    import numpy as np
    import torch
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    from bird_pipeline import BATCH_SIZE, SEED, TRAIN_EPOCHS, load_dataset, timed_call, training_batch_size
    from bird_pipeline.crnn import AudioCNN, AudioCRNN
    from bird_pipeline.torch_training import predict_torch, resolve_device, save_traced_model, train_torch

    if artifact_dir.exists() or output.exists():
        raise FileExistsError(f"The ablation run ID already exists: {args.run_id}")

    dataset = load_dataset()
    with (ROOT / "result" / args.reference_run_id / "best_validation.csv").open(encoding="utf-8-sig", newline="") as src:
        reference = next(row for row in csv.DictReader(src) if row["model_id"] == "crnn")
    if (reference["dataset_id"] != dataset.dataset_id or int(reference["epochs"]) != TRAIN_EPOCHS
            or reference["parameter"] != "learning_rate" or float(reference["value"]) != args.learning_rate):
        raise ValueError("The CRNN reference and the requested ablation require the same dataset, epochs and learning rate.")
    reference_dir = (runs / args.reference_run_id / "configurations" / "crnn" /
                     f"learning_rate-{reference['value']}" / "results" / dataset.dataset_id)
    metadata = json.loads((reference_dir / "crnn.json").read_text(encoding="utf-8"))
    if metadata["dataset_id"] != dataset.dataset_id or metadata["best_epoch"] != int(reference["best_epoch"]):
        raise ValueError("The CRNN checkpoint metadata differs from the selected reference.")

    X_train, y_train = dataset.load_split("train")
    X_val, y_val = dataset.load_split("val")
    batch_size = training_batch_size(len(y_train))
    if batch_size != BATCH_SIZE:
        raise ValueError("The ablation requires the configured batch size.")
    device = resolve_device("cuda")
    hardware = torch.cuda.get_device_name(device)
    if hardware != reference["device"]:
        raise ValueError(f"Expected the original GPU {reference['device']}; found {hardware}.")
    synchronize = partial(torch.cuda.synchronize, device)
    predict = partial(predict_torch, features=X_val, device=device, batch_size=batch_size)

    crnn_path = reference_dir / metadata["artifact"]
    crnn = torch.jit.load(str(crnn_path), map_location=device)
    crnn_predictions = predict(crnn)
    crnn_accuracy = accuracy_score(y_val, crnn_predictions)
    if not isclose(crnn_accuracy, float(reference["accuracy"]), abs_tol=1e-10):
        raise ValueError("The CRNN checkpoint did not reproduce the recorded validation accuracy.")

    artifact_dir.mkdir(parents=True)
    output.mkdir(parents=True)
    print(f"{hardware} | {dataset.dataset_id} | train={len(y_train)} val={len(y_val)} | "
          f"seed={SEED} batch={batch_size} epochs={TRAIN_EPOCHS} lr={args.learning_rate}", flush=True)
    torch.manual_seed(SEED)
    cnn = AudioCNN(AudioCRNN(*dataset.input_shape, len(dataset.class_names)))
    fit, selection, _, best_epoch, _ = train_torch(cnn, dataset, X_train, y_train, X_val, y_val, device, batch_size)
    cnn_path = artifact_dir / "cnn.pt"
    save_traced_model(cnn, prod(dataset.input_shape), cnn_path)
    cnn = torch.jit.load(str(cnn_path), map_location=device)
    cnn_predictions = predict(cnn)

    timings = {"CNN": [], "CRNN": []}
    for repeat in range(6):
        models = [("CNN", cnn), ("CRNN", crnn)]
        if repeat % 2:
            models.reverse()
        for name, model in models:
            _, elapsed = timed_call(predict, model, synchronize=synchronize)
            timings[name].append(1000 * elapsed / len(y_val))

    rows = []
    confusions = {}
    for name, model, predictions, train_seconds, select_seconds, epoch in (
        ("CNN", cnn, cnn_predictions, fit, selection, best_epoch),
        ("CRNN", crnn, crnn_predictions, float(reference["fit"]), float(reference["selection"]), int(reference["best_epoch"])),
    ):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val, predictions, labels=dataset.labels, average="macro", zero_division=0,
        )
        rows.append({
            "model": name, "dataset_id": dataset.dataset_id, "device": hardware,
            "accuracy": float(accuracy_score(y_val, predictions)), "macro_f1": float(f1),
            "macro_precision": float(precision), "macro_recall": float(recall),
            "parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            "fit_seconds": train_seconds, "selection_seconds": select_seconds,
            "predict_ms_per_clip": median(timings[name]), "best_epoch": epoch, "epochs": TRAIN_EPOCHS,
        })
        confusions[name] = confusion_matrix(y_val, predictions, labels=dataset.labels).tolist()
    if not isclose(rows[1]["macro_f1"], float(reference["f1"]), abs_tol=1e-10):
        raise ValueError("The CRNN checkpoint did not reproduce the recorded validation macro F1.")

    cnn_correct = cnn_predictions == y_val
    crnn_correct = crnn_predictions == y_val
    pairs = {
        "both_correct": int(np.count_nonzero(cnn_correct & crnn_correct)),
        "cnn_only_correct": int(np.count_nonzero(cnn_correct & ~crnn_correct)),
        "crnn_only_correct": int(np.count_nonzero(~cnn_correct & crnn_correct)),
        "both_incorrect": int(np.count_nonzero(~cnn_correct & ~crnn_correct)),
    }
    with (output / "ablation_validation.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    details = {
        "dataset_id": dataset.dataset_id, "dataset_run_id": args.dataset_run_id,
        "reference_run_id": args.reference_run_id, "reference_checkpoint": str(crnn_path.relative_to(ROOT)),
        "seed": SEED, "learning_rate": args.learning_rate, "batch_size": batch_size,
        "validation_clips": len(y_val), "class_names": dataset.class_names,
        "paired_validation_counts": pairs, "validation_confusions": confusions,
        "prediction_ms_per_clip_repeats": timings,
    }
    (output / "ablation_pairs.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(f"DONE {output}", flush=True)


if __name__ == "__main__":
    main()
