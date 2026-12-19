"""Перевірка формул звіту через SymPy, NumPy і прямі проходи PyTorch."""

import json
from pathlib import Path

import numpy as np
import sympy as sp
import torch
from torch.nn import functional as F

from fusion3d.model import DepthCompletion


@torch.inference_mode()
def main():
    """Перевірити формули звіту через SymPy, NumPy і прямі проходи PyTorch.

    Звіряє згортку, похідні, проєкцію, метрики та форми тензорів CNN;
    рахує параметри й операції згорток. Записує report/math_checks.json.
    Числові кроки навчання й оновлення параметрів не виконуються.
    """
    z = sp.symbols("z", real=True)
    derivative = sp.diff(sp.log(1 + sp.exp(z)), z)
    assert sp.simplify(derivative - 1 / (1 + sp.exp(-z))) == 0
    x = sp.Matrix(3, 3, sp.symbols("x:9", real=True))
    w = sp.Matrix(2, 2, sp.symbols("w:4", real=True))
    bias = sp.Symbol("b", real=True)
    convolution = sp.Matrix(
        2, 2, lambda i, j: bias + sum(w[u, v] * x[i + u, j + v] for u in range(2) for v in range(2))
    )
    values = dict(zip(x, range(1, 10), strict=True))
    values.update(dict(zip(w, (1, 0, 0, -1), strict=True)))
    values[bias] = 0
    expected = np.array(convolution.subs(values), dtype=np.float64)
    actual = F.conv2d(
        torch.arange(1, 10, dtype=torch.float64).reshape(1, 1, 3, 3),
        torch.tensor([[[[1.0, 0.0], [0.0, -1.0]]]], dtype=torch.float64),
    )
    np.testing.assert_allclose(actual[0, 0].numpy(), expected)
    objective = sum(convolution)
    assert (
        sp.simplify(sp.diff(objective, w[0, 0]) - sum(x[i, j] for i in range(2) for j in range(2)))
        == 0
    )
    fx, fy, cx, cy, X, Y, Z = sp.symbols("fx fy cx cy X Y Z", nonzero=True)
    u, v = fx * X / Z + cx, fy * Y / Z + cy
    assert sp.simplify((u - cx) * Z / fx - X) == 0
    assert sp.simplify((v - cy) * Z / fy - Y) == 0
    K = sp.Matrix([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    left, top = sp.symbols("left top")
    crop = sp.Matrix([[1, 0, -left], [0, 1, -top], [0, 0, 1]]) * K
    p, target = sp.symbols("p target", real=True)
    l1_derivative = sp.diff(sp.Abs(p - target), p)
    beta, gradient = sp.symbols("beta gradient", real=True)
    corrected_moment = (1 - beta) * gradient / (1 - beta)
    assert sp.simplify(corrected_moment - gradient) == 0
    assert sp.simplify((1 - beta) * gradient**2 / (1 - beta) - gradient**2) == 0
    assert sp.limit(2 * sp.tanh(z), z, sp.oo) == 2
    logits = sp.symbols("a:3", real=True)
    weights = [sp.exp(a) / sum(sp.exp(b) for b in logits) for a in logits]
    assert sp.simplify(sum(weights) - 1) == 0
    prediction = np.array([2.0, 4.0, 8.0])
    truth = np.array([1.0, 5.0, 10.0])
    error = prediction - truth
    torch.set_num_threads(2)
    model = DepthCompletion().eval()
    macs = []
    shapes = {}

    def record_shape(name):
        """Створити hook, який збереже вхідну й вихідну форми шару під його іменем."""

        def record(layer, inputs, output):
            """Записати форми тензорів поточного виклику шару до словника shapes."""
            shapes[name] = {"input": list(inputs[0].shape), "output": list(output.shape)}

        return record

    shape_handles = [
        layer.register_forward_hook(record_shape(name))
        for name, layer in (
            ("encoder3", model.backbone.encoder[3]),
            ("skip2", model.backbone.projections[2]),
            ("decoder2", model.backbone.decoder[0]),
        )
    ]
    handles = [
        layer.register_forward_hook(
            lambda layer, inputs, output: macs.append(
                int(np.prod(output.shape) * layer.in_channels * np.prod(layer.kernel_size))
            )
        )
        for layer in model.modules()
        if isinstance(layer, torch.nn.Conv2d)
    ]
    model(torch.zeros(1, 3, 176, 608), torch.zeros(1, 1, 176, 608), torch.zeros(1, 1, 176, 608))
    for handle in handles + shape_handles:
        handle.remove()
    assert shapes["encoder3"]["output"] == [1, 128, 22, 76]
    assert shapes["skip2"]["output"] == [1, 64, 44, 152]
    assert shapes["decoder2"]["input"] == [1, 192, 44, 152]
    assert shapes["decoder2"]["output"] == [1, 64, 44, 152]
    assert (
        np.add(shapes["encoder3"]["output"][1], shapes["skip2"]["output"][1])
        == shapes["decoder2"]["input"][1]
    )
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters == 628472
    result = {
        "softplus_derivative": str(sp.simplify(derivative)),
        "convolution_example": expected.tolist(),
        "convolution_gradient_checked": True,
        "l1_derivative": str(l1_derivative),
        "crop_K": str(crop),
        "camera_roundtrip_checked": True,
        "softmax_sum_checked": True,
        "parameters": parameters,
        "base_shapes": shapes,
        "base_parameters": sum(p.numel() for p in model.backbone.parameters()),
        "corrector_parameters": parameters - sum(p.numel() for p in model.backbone.parameters()),
        "conv_layers": len(macs),
        "conv_macs_full": int(np.sum(macs) * 4),
        "conv_gmacs_full": float(np.sum(macs) * 4 / 1e9),
        "adam_first_step_checked": True,
        "metrics_example": {
            "prediction": prediction.tolist(),
            "target": truth.tolist(),
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error**2))),
        },
        "training_executed": False,
    }
    source = Path("report/results-source.json")
    if source.exists():
        data = json.loads(source.read_text())
        metrics = data["test"]
        result["m0_vs_b2_percent"] = float(
            (1 - np.float64(metrics["M0"]["mae_m"]) / metrics["B2"]["mae_m"]) * 100
        )
    output = Path("report/math_checks.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
