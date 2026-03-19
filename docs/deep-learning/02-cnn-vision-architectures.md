# Track 10 — Convolutional Neural Networks & Vision Architectures

```mermaid
flowchart LR
    L1["LeNet-5 (1998)\nConv + Pool + FC"] --> L2["AlexNet (2012)\nReLU + Dropout + GPU"]
    L2 --> L3["VGG (2014)\nStacked 3×3 Convs"]
    L3 --> L4["ResNet (2015)\ny = F(x) + x Skip Connections"]
    L4 --> L5["MobileNet / EfficientNet\nDepthwise Separable + 1×1 Bottlenecks"]
```

## Output Spatial Dimension Formula
For input height $H$, kernel $K$, padding $P$, stride $S$:
$$
H_{\text{out}} = \left\lfloor \frac{H + 2P - K}{S} \right\rfloor + 1
$$

## Why ResNet Skip Connections Solved Deep Degradation (He et al., 2015)
With $\mathbf{y} = \mathcal{F}(\mathbf{x}; W) + \mathbf{x}$, the backward gradient is:
$$
\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \left(1 + \frac{\partial \mathcal{F}}{\partial \mathbf{x}}\right)
$$
The additive $+1$ term creates an unimpeded **gradient highway** straight back to early layers even at 100+ layers deep!

- Code: `src/ml_masterclass/deep_learning/cnn.py`, `resnet.py`
