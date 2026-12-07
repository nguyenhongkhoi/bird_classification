import argparse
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
    "models/03_sklearn_mlp.ipynb",
    "models/04_pytorch_mlp.ipynb",
    "models/05_crnn.ipynb",
    "06_compare.ipynb",
)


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


def main():
    parser = argparse.ArgumentParser(description="Run the training notebooks and preserve cell outputs.")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--final-test", action="store_true", help="Evaluate the validation winner on test.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        parser.error("--run-id must begin with a letter or digit and contain only letters, digits, _, . or -")

    output = ROOT / "result" / args.run_id
    artifacts = ROOT / "artifacts" / "runs" / args.run_id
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
        for notebook in NOTEBOOKS:
            run_notebook(notebook, output, env)
    print("RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
