import math
import cv2
import numpy as np
from scipy import ndimage


def remove_padding(img: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Crop away all-black rows/columns around the drawing."""
    rows_with_ink = np.where(img.sum(axis=1) != 0)[0]
    cols_with_ink = np.where(img.sum(axis=0) != 0)[0]

    # Blank image: nothing to crop
    if rows_with_ink.size == 0 or cols_with_ink.size == 0:
        rows, cols = img.shape
        return img, rows, cols

    img = img[
        rows_with_ink[0] : rows_with_ink[-1] + 1,
        cols_with_ink[0] : cols_with_ink[-1] + 1,
    ]
    rows, cols = img.shape
    return img, rows, cols


def resize_bounding_box(
    img: np.ndarray, rows: int, cols: int, box_size: int = 48
) -> tuple[np.ndarray, int, int]:
    """Resize the bounding box so its largest side fits `box_size`."""
    if rows == 0 or cols == 0:
        return img, rows, cols

    if rows > cols:
        factor = float(box_size) / rows
        rows = box_size
        cols = max(1, int(round(cols * factor)))
        img = cv2.resize(img, (cols, rows), interpolation=cv2.INTER_AREA)
    else:
        factor = float(box_size) / cols
        cols = box_size
        rows = max(1, int(round(rows * factor)))
        img = cv2.resize(img, (cols, rows), interpolation=cv2.INTER_AREA)

    return img, rows, cols


def get_best_shift(img: np.ndarray) -> tuple[int, int]:
    if img.sum() == 0:
        return 0, 0
    cy, cx = ndimage.center_of_mass(img)
    rows, cols = img.shape
    shiftx = int(np.round(cols / 2.0 - cx))
    shifty = int(np.round(rows / 2.0 - cy))
    return shiftx, shifty


def shift(img: np.ndarray, sx: int, sy: int) -> np.ndarray:
    # shift order is (rows, cols) = (y, x); order=0 keeps integer shifts exact
    return ndimage.shift(img, (sy, sx), order=0, mode="constant", cval=0.0)


def prep_img(
    img: np.ndarray, target_size: int = 64, box_size: int = 48, center: bool = True
) -> np.ndarray:
    """
    Preprocess a grayscale canvas image into a normalized (target_size, target_size)
    float32 array in [0.0, 1.0], matching ChineseCharacterCNN's expected input.
    """
    img = img.astype(np.float32) / 255.0

    # If blank, return zeroed target_size array
    if img.max() == img.min():
        return np.zeros((target_size, target_size), dtype=np.float32)

    if center:
        # Remove black space around the character
        img, rows, cols = remove_padding(img)
        # Resize bounding box to fit inside box_size x box_size (48x48 inside 64x64)
        img, rows, cols = resize_bounding_box(img, rows, cols, box_size=box_size)

        # Pad back to target_size x target_size
        cols_padding = (
            int(math.ceil((target_size - cols) / 2.0)),
            int(math.floor((target_size - cols) / 2.0)),
        )
        rows_padding = (
            int(math.ceil((target_size - rows) / 2.0)),
            int(math.floor((target_size - rows) / 2.0)),
        )
        img = np.pad(img, (rows_padding, cols_padding), mode="constant")

        # Shift character to center using its center of mass
        shiftx, shifty = get_best_shift(img)
        img = shift(img, shiftx, shifty)
    else:
        img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)

    return np.clip(img, 0.0, 1.0).astype(np.float32)