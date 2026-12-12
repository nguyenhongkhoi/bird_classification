import os
from functools import partial

import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score

from . import LEARNING_RATE, SEED, fit_epochs, macro_f1


def resolve_device(name):
    if name == "auto":
        name = os.environ.get("BIRD_TORCH_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError('Thiết bị phải là "auto", "cpu" hoặc "cuda".')
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch không thấy CUDA.")
    return device


def predict_torch(model, features, device, batch_size):
    model.eval()
    with torch.inference_mode():
        batches = torch.from_numpy(features).split(batch_size)
        return np.concatenate([model(batch.to(device)).argmax(dim=1).cpu().numpy() for batch in batches])


def train_torch(model, dataset, X_train, y_train, X_val, y_val, device, batch_size):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    inputs, targets = torch.from_numpy(X_train), torch.from_numpy(y_train)
    generator = torch.Generator().manual_seed(SEED)

    def train_epoch():
        model.train()
        order = torch.randperm(len(inputs), generator=generator)
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs[indices].to(device))
            loss = criterion(logits, targets[indices].to(device))
            loss.backward()
            optimizer.step()

    def validate():
        predictions = predict_torch(model, X_val, device, batch_size)
        return accuracy_score(y_val, predictions), macro_f1(y_val, predictions, dataset.labels)

    def checkpoint():
        return {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}

    synchronize = partial(torch.cuda.synchronize, device) if device.type == "cuda" else None
    return fit_epochs(train_epoch, validate, checkpoint, model.load_state_dict, synchronize=synchronize)


def save_traced_model(model, input_dim, path):
    example = torch.zeros(2, input_dim, device=next(model.parameters()).device)
    with torch.no_grad():
        traced = torch.jit.trace(model.eval(), example)
    torch.jit.save(traced, str(path))
