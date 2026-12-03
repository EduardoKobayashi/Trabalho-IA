import json
import sys
from pathlib import Path
import tkinter as tk
from tkinter import font as tkfont
import ttkbootstrap as ttk
import numpy as np
import torch
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR if (BASE_DIR / "model.py").exists() else BASE_DIR / "src"
ROOT_DIR = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from model import ChineseCharacterCNN

WEIGHTS_PATH = SRC_DIR / "best_model.pth"
CLASSES_PATH = ROOT_DIR / "classes.json"
IMAGE_SIZE = 64
TOP_K = 10


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_classes(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"classes.json não encontrado em '{path}'.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pytorch_model(
    weights_path: Path, num_classes: int, device: torch.device
) -> ChineseCharacterCNN:
    if not weights_path.exists():
        raise FileNotFoundError(f"Pesos não encontrados em '{weights_path}'.")
    model = ChineseCharacterCNN(num_classes=num_classes)
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def pick_cjk_font(root: tk.Tk) -> str:
    """Escolhe uma fonte instalada com bom suporte a caracteres chineses (CJK)."""
    available = set(tkfont.families(root))
    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "WenQuanYi Zen Hei",
        "Droid Sans Fallback",
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    for name in candidates:
        if name in available:
            return name
    return "TkDefaultFont"


device = get_device()
classes = load_classes(CLASSES_PATH)
model = load_pytorch_model(WEIGHTS_PATH, len(classes), device)

window = ttk.Window()
window.title("Canvas - Reconhecimento de Caracteres")
window.attributes("-fullscreen", True)

CJK_FONT = pick_cjk_font(window)

# Configurações de desenho
COLOR = "white"
# Traço um pouco mais fino (18 vs 34) para preservar detalhes de ideogramas em 64x64
BRUSH_SIZE = 10
CANVAS_SIZE = 560
last_x, last_y = None, None

# Imagem oculta que espelha o canvas (evita ImageGrab, que falha no Wayland)
pil_img = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
pil_draw = ImageDraw.Draw(pil_img)


def draw_on_canvas(event, color=None):
    if color is None:
        color = COLOR

    global last_x, last_y, canvas

    if last_x is None or last_y is None:
        last_x, last_y = event.x, event.y

    width = BRUSH_SIZE * (2 if color == "black" else 1)

    canvas.create_line(
        last_x,
        last_y,
        event.x,
        event.y,
        width=width,
        fill=color,
        capstyle=tk.ROUND,
        smooth=True,
    )

    fill = 255 if color == "white" else 0
    pil_draw.line((last_x, last_y, event.x, event.y), fill=fill, width=width)
    r = width / 2
    pil_draw.ellipse(
        (event.x - r, event.y - r, event.x + r, event.y + r), fill=fill
    )

    last_x, last_y = event.x, event.y


@torch.no_grad()
def predict_canvas(img_array: np.ndarray, k: int = TOP_K) -> tuple[list[float], list[int]]:
    tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, 64, 64)
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0]
    top_probs, top_idx = probs.topk(min(k, len(classes)))
    return top_probs.cpu().tolist(), top_idx.cpu().tolist()


def getter(widget=None):
    resized = pil_img.resize((IMAGE_SIZE, IMAGE_SIZE))
    array = np.asarray(resized, dtype=np.float32)

    global text_label, pred_text
    if array.max() != array.min():
        processed = array / 255.0
        processed = 1.0 - processed

        top_probs, top_idx = predict_canvas(processed, k=TOP_K)

        best_char = classes[top_idx[0]]
        pred_text.set(f"Predição: {best_char}")

        for i in range(TOP_K):
            if i < len(top_idx):
                char = classes[top_idx[i]]
                pct = top_probs[i] * 100.0
                text_label[i].set(f"{i + 1}. {char}  :  {pct:.2f} %")
            else:
                text_label[i].set("")
    else:
        pred_text.set("Predição: ")
        for i in range(TOP_K):
            text_label[i].set("")


def set_drawing():
    global COLOR
    COLOR = "white" if drawing_tool.get() == "pencil" else "black"


def clear_canvas(_=""):
    canvas.delete("all")
    pil_draw.rectangle((0, 0, CANVAS_SIZE, CANVAS_SIZE), fill=0)
    reset_mouse_position()

    global text_label, pred_text
    pred_text.set("Predição: ")
    for i in range(TOP_K):
        text_label[i].set("")


def reset_mouse_position():
    global last_x, last_y
    last_x, last_y = None, None


def label_factory(parent, text_variable):
    return ttk.Label(
        parent,
        textvariable=text_variable,
        font=(CJK_FONT, 19, "bold"),
        anchor="center",
    )


def load_icon(filename: str) -> tk.PhotoImage | None:
    for folder in (BASE_DIR, SRC_DIR, ROOT_DIR):
        icon_path = folder / filename
        if icon_path.exists():
            return tk.PhotoImage(file=str(icon_path))
    return None

def save_canvas_image(_=None):
    samples_dir = ROOT_DIR / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    out_path = samples_dir / "canvas_out.png"
    pil_img.save(out_path)
    print(f"Imagem salva em: {out_path}")


BG_COLOR = "#111422"

s = ttk.Style()
s.configure("TFrame", background=BG_COLOR)
s.configure("TLabel", background=BG_COLOR, foreground="#F0F0F0")

window.configure(bg="#0a0e19")

main = ttk.Frame(window)
main.grid_rowconfigure(0, weight=1, uniform="a")
main.grid_columnconfigure(0, weight=6, uniform="a")
main.grid_columnconfigure(1, weight=4, uniform="a")

# * Lado esquerdo (Canvas e ferramentas)
left_frame = ttk.Frame(main)
wrapper = ttk.Frame(left_frame)

wrapper.grid_rowconfigure((0, 1, 2, 3), weight=1)
wrapper.grid_columnconfigure(0, weight=1)
wrapper.grid_columnconfigure(1, weight=9)

drawing_tool = ttk.StringVar(value="pencil")

pencil_icon = load_icon("assets/pencil.png")
pencil_button = ttk.Radiobutton(
    wrapper,
    text="" if pencil_icon else "Lápis",
    image=pencil_icon,
    bootstyle="toolbutton",
    command=set_drawing,
    variable=drawing_tool,
    value="pencil",
)

eraser_icon = load_icon("assets/eraser.png")
erase_button = ttk.Radiobutton(
    wrapper,
    text="" if eraser_icon else "Borracha",
    image=eraser_icon,
    bootstyle="toolbutton",
    command=set_drawing,
    variable=drawing_tool,
    value="eraser",
)

clear_icon = load_icon("assets/clear.png")
clear_button = ttk.Button(
    wrapper,
    text="" if clear_icon else "Limpar",
    image=clear_icon,
    bootstyle="danger-toolbutton",
    command=clear_canvas,
)

pencil_button.grid(row=0, column=0, sticky="nsew")
erase_button.grid(row=1, column=0, sticky="nsew", pady=(30, 285))
clear_button.grid(row=2, column=0, sticky="nsew")

canvas = tk.Canvas(wrapper, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black")
canvas.grid(row=0, column=1, rowspan=3, padx=(20, 0))

inst = ttk.Label(
    wrapper,
    text="Desenhar: Botão Esquerdo   |   Apagar: Botão Direito   |   Limpar: Botão do Meio / R   |   Sair: Esc   | Salvar: S",
    font=(CJK_FONT, 14, "bold"),
    anchor="center",
)
inst.grid(row=3, column=0, columnspan=2, pady=(20, 0))

wrapper.pack(expand=True)
left_frame.grid(row=0, column=0, sticky="nsew")

# * Lado direito (Predição e Top-10)
right_frame = ttk.Frame(main)
right_frame.grid_rowconfigure(tuple(range(TOP_K + 1)), weight=1)
right_frame.grid_columnconfigure(0, weight=1)

pred_text = tk.StringVar(value="Predição: ")
pred = ttk.Label(
    right_frame,
    textvariable=pred_text,
    font=(CJK_FONT, 30, "bold"),
    anchor="center",
)
pred.grid(row=0, column=0, sticky="nswe")

text_label = [tk.StringVar(value="") for _ in range(TOP_K)]

top1_label = label_factory(right_frame, text_label[0])
top1_label.configure(font=(CJK_FONT, 20, "bold underline"))
top1_label.grid(row=1, column=0, sticky="we")

for i in range(1, TOP_K):
    lbl = label_factory(right_frame, text_label[i])
    lbl.grid(row=i + 1, column=0, sticky="we")

getter(canvas)

right_frame.grid(row=0, column=1, sticky="nsew", pady=(0, 60))
main.pack(padx=30, pady=30, fill="both", expand=True)

# Eventos
canvas.bind("<Button-1>", draw_on_canvas)
canvas.bind("<B1-Motion>", draw_on_canvas)
canvas.bind("<ButtonRelease-1>", lambda _: [reset_mouse_position(), getter(canvas)])

canvas.bind("<Button-3>", lambda e: draw_on_canvas(e, "black"))
canvas.bind("<B3-Motion>", lambda e: draw_on_canvas(e, "black"))
canvas.bind("<ButtonRelease-3>", lambda _: [reset_mouse_position(), getter(canvas)])

window.bind("<Key-r>", clear_canvas)
window.bind("<Key-s>", save_canvas_image)
window.bind("<ButtonRelease-2>", clear_canvas)
window.bind("<space>", lambda _: getter(canvas))
window.bind("<Escape>", lambda _: window.destroy())

window.mainloop()