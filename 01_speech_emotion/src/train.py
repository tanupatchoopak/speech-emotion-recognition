"""A hand-written PyTorch training loop with early stopping on val Macro-F1."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro")


def train_one_epoch(model, loader, optimizer, loss_fn, device, scheduler=None, augment=None):
    """One pass over the training data. Returns (mean loss, macro-F1 on the fly)."""
    model.train()
    total_loss, n, preds, labels = 0.0, 0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if augment is not None:              # step 7: e.g. SpecAugment, applied to the batch on the GPU
            x = augment(x)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)                    # 1) forward
        loss = loss_fn(logits, y)            # 2) loss
        loss.backward()                      # 3) backward
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)   # guard against rare huge steps
        optimizer.step()                     # 4) update
        if scheduler is not None:            # learning-rate schedule stepped every batch
            scheduler.step()
        total_loss += loss.item() * len(y)
        n += len(y)
        preds.append(logits.argmax(1).cpu())
        labels.append(y.cpu())
    return total_loss / n, macro_f1(torch.cat(labels).numpy(), torch.cat(preds).numpy())


@torch.no_grad()
def predict(model, loader, device):
    """Logits and labels for a whole loader (on the CPU)."""
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        all_logits.append(model(x.to(device)).cpu())
        all_labels.append(torch.as_tensor(y))
    return torch.cat(all_logits), torch.cat(all_labels)


def evaluate(model, loader, loss_fn, device):
    """Returns (loss, macro-F1, predictions, labels)."""
    logits, labels = predict(model, loader, device)
    loss = loss_fn(logits, labels).item()
    preds = logits.argmax(1)
    return loss, macro_f1(labels.numpy(), preds.numpy()), preds.numpy(), labels.numpy()


def fit(model, train_loader, val_loader, device, epochs=40, lr=1e-3, weight_decay=1e-4,
        patience=10, loss_fn=None, augment=None, verbose=True):
    """Train with AdamW + one-cycle learning rate, keep the weights with the best val Macro-F1,
    and stop early when val Macro-F1 has not improved for `patience` epochs.

    Returns a list of per-epoch dicts (the training history).
    """
    model.to(device)
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    eval_loss_fn = nn.CrossEntropyLoss()
    if hasattr(loss_fn, "weight") and loss_fn.weight is not None:
        eval_loss_fn = nn.CrossEntropyLoss(weight=loss_fn.weight.cpu())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * len(train_loader))

    history, best_f1, best_state, best_epoch, waited = [], -1.0, None, 0, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_f1 = train_one_epoch(model, train_loader, optimizer, loss_fn, device,
                                               scheduler, augment)
        val_loss, val_f1, _, _ = evaluate(model, val_loader, eval_loss_fn, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_f1": train_f1,
                        "val_loss": val_loss, "val_f1": val_f1,
                        "lr": optimizer.param_groups[0]["lr"]})
        improved = val_f1 > best_f1
        if improved:
            best_f1, best_epoch, waited = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
        if verbose:
            print(f"ep {epoch:3d} | train loss {train_loss:.3f} f1 {train_f1:.3f} | "
                  f"val loss {val_loss:.3f} f1 {val_f1:.3f} | {time.time() - t0:4.1f}s"
                  + ("  *" if improved else ""))
        if waited >= patience:
            if verbose:
                print(f"early stop: no val improvement for {patience} epochs")
            break

    model.load_state_dict(best_state)
    if verbose:
        print(f"best val macro-F1 {best_f1:.3f} at epoch {best_epoch}")
    return history


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
