"""Avalia o modelo treinado no conjunto de teste.

Executar de dentro da pasta ``src/`` (mesma convencao do train.py):

    python evaluate.py
    python evaluate.py --weights best_model.pth --data ../chinese-character-dataset --out ../results

Saidas geradas em ``results/``:
    metrics.json                    acuracia, loss e numero de amostras
    classification_report.txt       precisao/recall/f1 por classe
    confusion_matrix.png            matriz de confusao (contagens)
    confusion_matrix_normalized.png matriz de confusao normalizada por linha
    predictions.csv                 previsao + confianca por amostra
    confused_pairs.csv              pares classe real x prevista mais confundidos
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from dataset import DATASET_PATH, build_dataloaders
from model import ChineseCharacterCNN

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "best_model.pth"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "results"
TOP_CONFUSED_PAIRS = 50


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(weights_path: Path, num_classes: int, device: torch.device) -> ChineseCharacterCNN:
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Pesos nao encontrados em '{weights_path}'.\n"
            "Rode o treino primeiro (python train.py) para gerar best_model.pth."
        )

    model = ChineseCharacterCNN(num_classes=num_classes)
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def run_inference(model, loader, criterion, device):
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    y_conf: list[np.ndarray] = []
    total_loss = 0.0
    total = 0

    for images, labels in tqdm(loader, desc="Avaliando", ncols=90):
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        probabilities = torch.softmax(logits, dim=1)
        confidence, predictions = probabilities.max(dim=1)

        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)

        y_true.append(labels.cpu().numpy())
        y_pred.append(predictions.cpu().numpy())
        y_conf.append(confidence.cpu().numpy())

    if total == 0:
        raise RuntimeError("Conjunto de teste vazio; nada para avaliar.")

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_conf = np.concatenate(y_conf)

    avg_loss = total_loss / total
    accuracy = float((y_true == y_pred).mean())
    return y_true, y_pred, y_conf, avg_loss, accuracy


def class_names(classes, num_classes: int) -> list[str]:
    if len(classes) == num_classes:
        return list(classes)
    return [str(i) for i in range(num_classes)]


def _cjk_font() -> str | None:
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "SimSun"):
        if candidate in available:
            return candidate
    return None


def save_confusion_matrices(cm: np.ndarray, names: list[str], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    n = cm.shape[0]
    size = max(6.0, min(24.0, n * 0.22))
    annotate = n <= 30

    font = _cjk_font()
    if font:
        plt.rcParams["font.sans-serif"] = [font]
        plt.rcParams["axes.unicode_minus"] = False
    tick_labels = names if font else [str(i) for i in range(n)]
    if not font:
        print("[aviso] Fonte com suporte a CJK nao encontrada; usando indices nos eixos.")

    for normalized, filename, title in (
        (False, "confusion_matrix.png", "Matriz de confusao (contagens)"),
        (True, "confusion_matrix_normalized.png", "Matriz de confusao (normalizada)"),
    ):
        if normalized:
            data = cm.astype(float)
            row_sums = data.sum(axis=1, keepdims=True)
            data = np.divide(data, row_sums, out=np.zeros_like(data), where=row_sums != 0)
            fmt = ".2f"
        else:
            data = cm
            fmt = "d"

        fig, ax = plt.subplots(figsize=(size, size))
        sns.heatmap(
            data,
            ax=ax,
            cmap="Blues",
            annot=annotate,
            fmt=fmt,
            cbar=True,
            xticklabels=tick_labels,
            yticklabels=tick_labels,
        )
        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real")
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=150)
        plt.close(fig)


def save_confused_pairs(cm: np.ndarray, names: list[str], out_dir: Path) -> None:
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), names[i], names[j]))
    pairs.sort(reverse=True)

    with open(out_dir / "confused_pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ocorrencias", "classe_real", "classe_prevista"])
        for count, real, predicted in pairs[:TOP_CONFUSED_PAIRS]:
            writer.writerow([count, real, predicted])


def save_predictions(y_true, y_pred, y_conf, names, out_dir: Path) -> None:
    with open(out_dir / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["indice", "classe_real", "classe_prevista", "acerto", "confianca"])
        for idx, (true_i, pred_i, conf) in enumerate(zip(y_true, y_pred, y_conf)):
            writer.writerow(
                [
                    idx,
                    names[int(true_i)],
                    names[int(pred_i)],
                    bool(int(true_i) == int(pred_i)),
                    f"{float(conf):.6f}",
                ]
            )


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Avalia a CNN no conjunto de teste.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Caminho do .pth treinado")
    parser.add_argument("--data", type=Path, default=DATASET_PATH, help="Pasta com os .npy processados")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Pasta de saida dos resultados")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="cuda, mps ou cpu (auto por padrao)")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else get_device()
    print(f"Dispositivo: {device}")
    print(f"Pesos: {args.weights}")
    print(f"Dados: {args.data}")

    if not args.data.exists():
        raise FileNotFoundError(
            f"Pasta de dados '{args.data}' nao encontrada.\n"
            "Gere os .npy com o prepare_data.py antes de avaliar."
        )

    loaders = build_dataloaders(
        dataset_path=args.data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    test_loader = loaders["test"]
    classes = loaders["classes"]
    num_classes = loaders["num_classes"]
    names = class_names(classes, num_classes)
    print(f"Classes: {num_classes} | Amostras de teste: {len(test_loader.dataset)}")

    model = load_model(args.weights, num_classes, device)
    criterion = nn.CrossEntropyLoss()

    y_true, y_pred, y_conf, avg_loss, accuracy = run_inference(model, test_loader, criterion, device)

    args.out.mkdir(parents=True, exist_ok=True)

    metrics = {
        "num_test_samples": int(len(y_true)),
        "num_classes": int(num_classes),
        "loss": float(avg_loss),
        "accuracy": float(accuracy),
        "weights": str(args.weights),
        "dataset": str(args.data),
        "device": str(device),
    }
    with open(args.out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    labels = np.arange(num_classes)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=names,
        zero_division=0,
    )
    with open(args.out / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    save_confusion_matrices(cm, names, args.out)
    save_confused_pairs(cm, names, args.out)
    save_predictions(y_true, y_pred, y_conf, names, args.out)

    print("\n================ RESULTADO ================")
    print(f"Loss media : {avg_loss:.4f}")
    print(f"Acuracia   : {accuracy:.2%}")
    print(f"Resultados salvos em: {args.out}")


if __name__ == "__main__":
    main()
