"""Inferencia: classifica UMA imagem de caractere manuscrito.

Executar de dentro da pasta ``src/`` (mesma convencao do train.py):

    python predict.py --image ../samples/exemplo.png
    python predict.py --image caminho.png --weights best_model.pth --topk 5

Observacao importante:
    A imagem e convertida para tons de cinza e redimensionada para 64x64.
    O parametro --scale define a faixa de valores enviada ao modelo e DEVE ser
    o mesmo usado na geracao dos dados de treino (prepare_data.py):
        none   -> mantem 0..255 (padrao, igual ao eval_tf=None do dataset.py)
        div255 -> normaliza para 0..1
    Se a acuracia no predict for muito diferente da avaliacao, ajuste --scale.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import ChineseCharacterCNN

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "best_model.pth"
DEFAULT_CLASSES = Path(__file__).resolve().parent.parent / "classes.json"
IMAGE_SIZE = 64


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_classes(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"classes.json nao encontrado em '{path}'.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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


def preprocess(image_path: Path, size: int, scale: str) -> torch.Tensor:
    if not image_path.exists():
        raise FileNotFoundError(f"Imagem nao encontrada em '{image_path}'.")

    image = Image.open(image_path).convert("L").resize((size, size))
    array = np.asarray(image, dtype=np.float32)
    if scale == "div255":
        array = array / 255.0

    tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    return tensor


@torch.no_grad()
def predict_topk(model, tensor, k):
    logits = model(tensor)
    probabilities = torch.softmax(logits, dim=1)[0]
    top_probs, top_idx = probabilities.topk(k)
    return top_probs.cpu().tolist(), top_idx.cpu().tolist()


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Classifica uma imagem de caractere.")
    parser.add_argument("--image", type=Path, required=True, help="Imagem de entrada")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Caminho do .pth treinado")
    parser.add_argument("--classes", type=Path, default=DEFAULT_CLASSES, help="classes.json (indice -> caractere)")
    parser.add_argument("--img-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--scale", choices=["none", "div255"], default="none")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--device", type=str, default=None, help="cuda, mps ou cpu (auto por padrao)")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else get_device()

    classes = load_classes(args.classes)
    model = load_model(args.weights, len(classes), device)

    tensor = preprocess(args.image, args.img_size, args.scale).to(device)
    k = max(1, min(args.topk, len(classes)))
    probabilities, indices = predict_topk(model, tensor, k)

    print(f"\nImagem: {args.image}")
    print(f"Dispositivo: {device} | classes: {len(classes)} | scale: {args.scale}")
    print("\nTop previsoes:")
    for rank, (probability, index) in enumerate(zip(probabilities, indices), start=1):
        name = classes[index] if index < len(classes) else str(index)
        print(f"  {rank}. {name}  ({probability * 100:.2f}%)")

    best_index = indices[0]
    best_name = classes[best_index] if best_index < len(classes) else str(best_index)
    print(f"\nCaractere previsto: {best_name} ({probabilities[0] * 100:.2f}%)")


if __name__ == "__main__":
    main()
