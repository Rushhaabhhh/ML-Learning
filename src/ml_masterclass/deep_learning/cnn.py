"""2D Convolution (forward & exact backward), Pooling layers, and Depthwise Separable Conv2D."""

from __future__ import annotations

from ml_masterclass.math_core.linalg import Matrix, zeros

def pad2d(img: Matrix, pad: int) -> Matrix:
    if pad == 0:
        return [row[:] for row in img]
    h, w = len(img), len(img[0])
    out = zeros(h + 2 * pad, w + 2 * pad)
    for r in range(h):
        for c in range(w):
            out[r + pad][c + pad] = img[r][c]
    return out

def conv2d_forward(img: Matrix, kernel: Matrix, bias: float = 0.0, stride: int = 1, pad: int = 0) -> Matrix:
    """Single-channel 2D cross-correlation (standard deep learning Conv2D)."""
    padded = pad2d(img, pad)
    h, w = len(padded), len(padded[0])
    kh, kw = len(kernel), len(kernel[0])
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1
    out = zeros(out_h, out_w)
    for r in range(out_h):
        for c in range(out_w):
            val = bias
            for kr in range(kh):
                for kc in range(kw):
                    val += padded[r * stride + kr][c * stride + kc] * kernel[kr][kc]
            out[r][c] = val
    return out

def conv2d_backward(
    img: Matrix,
    kernel: Matrix,
    grad_out: Matrix,
    stride: int = 1,
    pad: int = 0,
) -> tuple[Matrix, Matrix, float]:
    """Exact backward pass returning `(grad_img, grad_kernel, grad_bias)`."""
    padded = pad2d(img, pad)
    h_p, w_p = len(padded), len(padded[0])
    kh, kw = len(kernel), len(kernel[0])
    out_h, out_w = len(grad_out), len(grad_out[0])

    grad_padded = zeros(h_p, w_p)
    grad_kernel = zeros(kh, kw)
    grad_bias = 0.0

    for r in range(out_h):
        for c in range(out_w):
            go = grad_out[r][c]
            grad_bias += go
            for kr in range(kh):
                for kc in range(kw):
                    grad_kernel[kr][kc] += padded[r * stride + kr][c * stride + kc] * go
                    grad_padded[r * stride + kr][c * stride + kc] += kernel[kr][kc] * go

    h_in, w_in = len(img), len(img[0])
    grad_img = [[grad_padded[r + pad][c + pad] for c in range(w_in)] for r in range(h_in)]
    return grad_img, grad_kernel, grad_bias


def max_pool2d(img: Matrix, size: int = 2, stride: int | None = None) -> Matrix:
    s = stride or size
    h, w = len(img), len(img[0])
    out_h = (h - size) // s + 1
    out_w = (w - size) // s + 1
    return [
        [
            max(img[r * s + dr][c * s + dc] for dr in range(size) for dc in range(size))
            for c in range(out_w)
        ]
        for r in range(out_h)
    ]

def avg_pool2d(img: Matrix, size: int = 2, stride: int | None = None) -> Matrix:
    s = stride or size
    h, w = len(img), len(img[0])
    out_h = (h - size) // s + 1
    out_w = (w - size) // s + 1
    area = float(size * size)
    return [
        [
            sum(img[r * s + dr][c * s + dc] for dr in range(size) for dc in range(size)) / area
            for c in range(out_w)
        ]
        for r in range(out_h)
    ]

def global_avg_pool2d(img: Matrix) -> float:
    total = sum(v for row in img for v in row)
    return total / (len(img) * len(img[0]))


def flatten2d(image: Matrix) -> list[float]:
    """Flatten a feature map in row-major order."""
    return [element for row in image for element in row]
