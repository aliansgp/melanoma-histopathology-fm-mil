"""5-fold stratified cross-validation and checkpoint saving for MIL models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tqdm.auto import tqdm


def evaluate_5fold(
    bags: list[dict],
    model_cls: type[nn.Module],
    name: str,
    device: torch.device,
    multitask: bool = False,
    epochs: int = 20,
    lr: float = 3e-4,
    seed: int = 42,
    save_path: Path | None = None,
) -> dict:
    """Train and evaluate an MIL model with 5-fold stratified CV."""
    labels = np.array([b["label"] for b in bags])
    in_dim = bags[0]["feats"].shape[-1]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs, accs, f1s, til_rs = [], [], [], []
    best_overall_auc = -1.0
    best_overall_state = None
    last_model, last_val = None, None

    folds = list(skf.split(np.zeros(len(labels)), labels))
    for fold, (tr_idx, va_idx) in enumerate(tqdm(folds, desc=name)):
        model = model_cls(in_dim=in_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        pw = torch.tensor(float((labels[tr_idx] == 0).sum() / max(1, (labels[tr_idx] == 1).sum())), device=device)
        bce = nn.BCEWithLogitsLoss(pos_weight=pw)
        best_auc, best_state = -1.0, None

        for _ in tqdm(range(epochs), desc=f"Fold {fold + 1}/5", leave=False):
            model.train()
            np.random.shuffle(tr_idx)
            for i in tr_idx:
                x = bags[i]["feats"].to(device)
                y = torch.tensor(float(bags[i]["label"]), device=device)
                opt.zero_grad()
                logit, _, tme_pred = model(x, bags[i]["coords"])
                loss = bce(logit, y)
                if multitask and tme_pred is not None:
                    loss = loss + 0.5 * F.smooth_l1_loss(tme_pred, bags[i]["tme"].to(device))
                loss.backward()
                opt.step()

            model.eval()
            probs, y_true = [], []
            with torch.no_grad():
                for i in va_idx:
                    logit, _, _ = model(bags[i]["feats"].to(device), bags[i]["coords"])
                    probs.append(torch.sigmoid(logit).item())
                    y_true.append(bags[i]["label"])
            auc = roc_auc_score(y_true, probs)
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        probs, y_true, pred_tils, true_tils = [], [], [], []
        with torch.no_grad():
            for i in va_idx:
                logit, _, tme_pred = model(bags[i]["feats"].to(device), bags[i]["coords"])
                probs.append(torch.sigmoid(logit).item())
                y_true.append(bags[i]["label"])
                if tme_pred is not None:
                    pred_tils.extend(tme_pred[:, 1].cpu().numpy())
                    true_tils.extend(bags[i]["tme"][:, 1].numpy())

        fold_auc = roc_auc_score(y_true, probs)
        preds = [1 if p >= 0.5 else 0 for p in probs]
        aucs.append(fold_auc)
        accs.append(accuracy_score(y_true, preds))
        f1s.append(f1_score(y_true, preds, average="macro"))
        if pred_tils and np.std(true_tils) > 0:
            til_rs.append(pearsonr(true_tils, pred_tils)[0])
        if fold_auc > best_overall_auc:
            best_overall_auc = fold_auc
            best_overall_state = best_state
        last_model, last_val = model, [bags[i] for i in va_idx]

    if save_path is not None and best_overall_state is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_class": model_cls.__name__,
                "in_dim": in_dim,
                "state_dict": best_overall_state,
                "best_fold_auc": float(best_overall_auc),
                "cv_auc_mean": float(np.mean(aucs)),
                "cv_auc_std": float(np.std(aucs)),
            },
            save_path,
        )

    res = {
        "auc_m": float(np.mean(aucs)),
        "auc_s": float(np.std(aucs)),
        "acc": float(np.mean(accs)),
        "f1": float(np.mean(f1s)),
        "til_r": float(np.mean(til_rs)) if til_rs else float("nan"),
        "model": last_model,
        "val": last_val,
    }
    print(
        f"[Done] {name}: AUROC = {res['auc_m']:.3f} ± {res['auc_s']:.3f} "
        f"| Acc = {res['acc']:.3f} | F1 = {res['f1']:.3f} | TIL-r = {res['til_r']:.3f}"
    )
    return res
