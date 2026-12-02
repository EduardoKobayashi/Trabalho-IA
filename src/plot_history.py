"""Gera as curvas de treino (loss e acuracia) a partir do historico por epoca.

Formato esperado do CSV (cabecalho obrigatorio):
    epoch,train_loss,train_acc,val_loss,val_acc
    1,1.36,64.72,0.26,92.66
    ...

Os valores de acuracia podem vir em fracao (0-1) ou em porcentagem (0-100);
o script detecta automaticamente.

Uso (a partir da raiz do projeto):
    python src/plot_history.py
    python src/plot_history.py --history results/history.csv --out results
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_HISTORY = Path(__file__).resolve().parent.parent / "results" / "history.csv"
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "results"


def load_history(path: Path) -> dict[str, list[float]]:
    if not path.exists():
        raise FileNotFoundError(f"Historico nao encontrado em '{path}'.")

    data: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    required = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or any(col not in reader.fieldnames for col in required):
            raise ValueError(f"CSV precisa das colunas: {', '.join(required)}")
        for row in reader:
            for col in required:
                data[col].append(float(row[col]))
    return data


def _to_percent(values: list[float]) -> list[float]:
    return [v * 100.0 if max(values) <= 1.5 else v for v in values]


def plot_curves(history: dict[str, list[float]], out_dir: Path) -> tuple[Path, Path]:
    epochs = history["epoch"]
    train_acc = _to_percent(history["train_acc"])
    val_acc = _to_percent(history["val_acc"])
    best_epoch = epochs[val_acc.index(max(val_acc))]

    loss_path = out_dir / "curves_loss.png"
    acc_path = out_dir / "curves_accuracy.png"

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_loss"], marker="o", label="Treino")
    ax.plot(epochs, history["val_loss"], marker="s", label="Validacao")
    ax.set_xlabel("Epoca")
    ax.set_ylabel("Loss")
    ax.set_title("Curva de perda (loss)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(loss_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_acc, marker="o", label="Treino")
    ax.plot(epochs, val_acc, marker="s", label="Validacao")
    ax.scatter([best_epoch], [max(val_acc)], color="red", zorder=5)
    ax.annotate(
        f"melhor val: {max(val_acc):.2f}% (ep. {int(best_epoch)})",
        (best_epoch, max(val_acc)),
        textcoords="offset points",
        xytext=(6, -12),
        color="red",
    )
    ax.set_xlabel("Epoca")
    ax.set_ylabel("Acuracia (%)")
    ax.set_title("Curva de acuracia")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(acc_path, dpi=150)
    plt.close(fig)

    return loss_path, acc_path


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Gera curvas de treino a partir do history.csv.")
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    history = load_history(args.history)
    args.out.mkdir(parents=True, exist_ok=True)
    loss_path, acc_path = plot_curves(history, args.out)

    best_epoch = history["epoch"][history["val_acc"].index(max(history["val_acc"]))]
    print(f"Epocas lidas: {len(history['epoch'])}")
    print(f"Melhor validacao: {max(_to_percent(history['val_acc'])):.2f}% (epoca {int(best_epoch)})")
    print(f"Salvo: {loss_path}")
    print(f"Salvo: {acc_path}")


if __name__ == "__main__":
    main()
