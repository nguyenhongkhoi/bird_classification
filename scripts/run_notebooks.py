import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
KERNEL_NAME = "bird-classification-run"
NOTEBOOKS = (
    "00_preprocess.ipynb",
    "models/01_random_forest.ipynb",
    "models/02_knn.ipynb",
    "models/04_pytorch_mlp.ipynb",
    "models/05_crnn.ipynb",
    "06_compare.ipynb",
)
SWEEP_CONFIGS = (
    ("models/01_random_forest.ipynb", "random_forest", "max_depth", "BIRD_RF_MAX_DEPTH", (25, 15, 35)),
    ("models/02_knn.ipynb", "knn", "n_neighbors", "BIRD_KNN_NEIGHBORS", (5, 3, 9)),
    ("models/04_pytorch_mlp.ipynb", "pytorch_mlp", "learning_rate", "BIRD_LEARNING_RATE", (0.001, 0.0003, 0.003)),
    ("models/05_crnn.ipynb", "crnn", "learning_rate", "BIRD_LEARNING_RATE", (0.001, 0.0003, 0.003)),
)
SWEEP_FIELDS = (
    "model_id", "name", "parameter", "value", "baseline", "dataset_id", "split_by",
    "device", "accuracy", "f1", "precision", "recall", "fit", "selection", "predict_ms",
    "best_epoch", "epochs", "size",
)
RUN_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.-]*"


def write_kernel_spec(jupyter_path):
    directory = jupyter_path / "kernels" / KERNEL_NAME
    directory.mkdir(parents=True)
    spec = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Bird classification",
        "language": "python",
    }
    (directory / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")


def run_notebook(relative_path, output, env):
    source = ROOT / "notebooks" / relative_path
    destination = output / "notebooks" / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(source, as_version=4)
    client = NotebookClient(notebook, kernel_name=KERNEL_NAME, timeout=None)
    print(f"START {relative_path}", flush=True)
    try:
        client.execute(cwd=str(ROOT), env=env)
    finally:
        nbformat.write(notebook, destination)
    print(f"DONE {relative_path}", flush=True)


def write_sweep_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SWEEP_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_sweep(output, artifacts, dataset_artifacts, env):
    if dataset_artifacts == artifacts:
        run_notebook(NOTEBOOKS[0], output, env)
    dataset_id = json.loads((dataset_artifacts / "active_dataset.json").read_text(encoding="utf-8"))["dataset_id"]
    metadata = json.loads(
        (dataset_artifacts / "processed" / dataset_id / "metadata.json").read_text(encoding="utf-8")
    )
    if metadata["preprocessing"]["split_by"] != "clip":
        raise ValueError("The sweep requires the shared clip-level dataset split.")
    print(f"SWEEP_DATASET {dataset_id} split=clip", flush=True)
    rows, winners = [], []
    for notebook, model_id, parameter, setting, values in SWEEP_CONFIGS:
        configurations = []
        for index, value in enumerate(values):
            config = Path("configurations") / model_id / f"{parameter}-{value}"
            config_artifacts = artifacts / config
            config_artifacts.mkdir(parents=True)
            config_env = {
                **env,
                "BIRD_ARTIFACTS_DIR": str(config_artifacts),
                "BIRD_DATASET_ARTIFACTS_DIR": str(dataset_artifacts),
                "BIRD_CHECKPOINT_METRIC": "accuracy",
                "BIRD_TORCH_DEVICE": "cuda",
                setting: str(value),
            }
            print(f"SWEEP_START {model_id} {parameter}={value}", flush=True)
            run_notebook(notebook, output / config, config_env)
            result_path = config_artifacts / "results" / dataset_id / f"{model_id}.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))
            row = dict(result, parameter=parameter, value=value, baseline=index == 0)
            rows.append(row)
            configurations.append(row)
            print(f"SWEEP_RESULT {model_id} {parameter}={value} "
                  f"accuracy={row['accuracy']:.4f} f1={row['f1']:.4f}", flush=True)
        winners.append(max(configurations, key=lambda row: (row["accuracy"], row["f1"])))
    write_sweep_table(output / "sweep_validation.csv", rows)
    winners.sort(key=lambda row: (-row["accuracy"], -row["f1"]))
    write_sweep_table(output / "best_validation.csv", winners)


def main():
    parser = argparse.ArgumentParser(description="Run the training notebooks and preserve cell outputs.")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--final-test", action="store_true", help="Evaluate the validation winner on test.")
    mode.add_argument("--sweep", action="store_true", help="Compare three settings per model on validation.")
    parser.add_argument("--dataset-run-id", help="For --sweep, reuse the processed split from this run.")
    args = parser.parse_args()
    if not re.fullmatch(RUN_ID_PATTERN, args.run_id):
        parser.error("--run-id must begin with a letter or digit and contain only letters, digits, _, . or -")
    if args.dataset_run_id and (not args.sweep or not re.fullmatch(RUN_ID_PATTERN, args.dataset_run_id)):
        parser.error("--dataset-run-id requires --sweep and a valid run ID")

    output = ROOT / "result" / args.run_id
    artifacts = ROOT / "artifacts" / "runs" / args.run_id
    dataset_artifacts = artifacts.with_name(args.dataset_run_id) if args.dataset_run_id else artifacts
    if args.dataset_run_id and not (dataset_artifacts / "active_dataset.json").is_file():
        parser.error("No processed dataset exists for --dataset-run-id")
    output.mkdir(parents=True, exist_ok=False)
    artifacts.mkdir(parents=True, exist_ok=False)
    temporary = artifacts / "tmp"
    temporary.mkdir()
    print(f"RESULT_DIR {output}", flush=True)
    with TemporaryDirectory(dir=artifacts) as staging:
        jupyter_path = Path(staging)
        write_kernel_spec(jupyter_path)
        path_entries = [str(jupyter_path)]
        if os.environ.get("JUPYTER_PATH"):
            path_entries.append(os.environ["JUPYTER_PATH"])
        os.environ["JUPYTER_PATH"] = os.pathsep.join(path_entries)
        os.environ["JUPYTER_RUNTIME_DIR"] = str(temporary)
        env = os.environ.copy()
        env.update(
            BIRD_ARTIFACTS_DIR=str(artifacts),
            BIRD_RESULT_DIR=str(output),
            BIRD_FINAL_TEST="1" if args.final_test else "0",
            TEMP=str(temporary),
            TMP=str(temporary),
            TORCH_HOME=str(artifacts / "torch-cache"),
            MPLCONFIGDIR=str(artifacts / "matplotlib-cache"),
        )
        if args.sweep:
            run_sweep(output, artifacts, dataset_artifacts, env)
        else:
            for notebook in NOTEBOOKS:
                run_notebook(notebook, output, env)
    print("RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
