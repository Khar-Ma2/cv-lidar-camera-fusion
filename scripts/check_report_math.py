"""Reproduce report examples with SymPy, NumPy and CPU forward passes; no training."""

import json
import platform
from pathlib import Path

import numpy as np
import sympy as sp
import torch
from torch import nn
from torch.nn import functional as F

from fusion3d.data.prepare import write_json
from fusion3d.geometry.camera import project, rasterize, transformed_intrinsics
from fusion3d.models.multiscale import build_model


def finite_difference(function, value, epsilon=1e-6):
    gradient = np.zeros_like(value, dtype=np.float64)
    for index in np.ndindex(value.shape):
        plus, minus = value.copy(), value.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        gradient[index] = (function(plus) - function(minus)) / (2 * epsilon)
    return gradient


def convolution():
    xs, ws, bias = sp.symbols("x0:16"), sp.symbols("w0:9"), sp.Symbol("b")
    x, w = sp.Matrix(4, 4, xs), sp.Matrix(3, 3, ws)
    y = sp.Matrix(
        2, 2, lambda i, j: bias + sum(x[i + a, j + b] * w[a, b] for a in range(3) for b in range(3))
    )
    upstream = sp.Matrix([[1, 2], [3, 4]])
    objective = sum(upstream[i, j] * y[i, j] for i in range(2) for j in range(2))
    xv = np.arange(1, 17, dtype=np.float64).reshape(4, 4)
    wv = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float64)
    values = dict(zip(xs, xv.flat, strict=True)) | dict(zip(ws, wv.flat, strict=True)) | {bias: 0}
    symbolic_x = np.array([float(sp.diff(objective, v).subs(values)) for v in xs]).reshape(4, 4)
    symbolic_w = np.array([float(sp.diff(objective, v).subs(values)) for v in ws]).reshape(3, 3)

    def forward(a, b, c=0.0, padding=0):
        return F.conv2d(
            torch.from_numpy(a)[None, None],
            torch.from_numpy(b)[None, None],
            torch.tensor([c], dtype=torch.float64),
            padding=padding,
        )[0, 0].numpy()

    g = np.array(upstream, dtype=np.float64)
    numerical_x = finite_difference(lambda a: np.sum(forward(a, wv) * g), xv)
    numerical_w = finite_difference(lambda a: np.sum(forward(xv, a) * g), wv)
    np.testing.assert_allclose(symbolic_x, numerical_x, atol=1e-7)
    np.testing.assert_allclose(symbolic_w, numerical_w, atol=1e-7)
    np.testing.assert_allclose(forward(xv, wv), np.array(y.subs(values), dtype=np.float64))
    return {
        "input": xv.tolist(),
        "kernel": wv.tolist(),
        "bias": 0,
        "output_valid": forward(xv, wv).tolist(),
        "output_padding_1": forward(xv, wv, padding=1).tolist(),
        "upstream": g.tolist(),
        "gradient_input": symbolic_x.tolist(),
        "gradient_kernel": symbolic_w.tolist(),
        "gradient_bias": str(sp.diff(objective, bias)),
        "finite_difference_max_error": float(
            max(np.max(np.abs(symbolic_x - numerical_x)), np.max(np.abs(symbolic_w - numerical_w)))
        ),
    }


def elementary_layers():
    vector = np.array([-2.0, 0.0, 3.0])
    z = sp.symbols("z", real=True)
    softplus = sp.log(1 + sp.exp(z))
    assert sp.simplify(sp.diff(softplus, z) - 1 / (1 + sp.exp(-z))) == 0
    sample = np.array([-1.5, 0.0, 2.0, 21.0])
    soft = F.softplus(torch.from_numpy(sample)).numpy()
    pool = torch.tensor(
        [
            [
                [
                    [1.0, 4.0, 2.0, 3.0],
                    [0.0, 2.0, 5.0, 1.0],
                    [7.0, 6.0, 1.0, 0.0],
                    [3.0, 2.0, 4.0, 2.0],
                ]
            ]
        ],
        dtype=torch.float64,
    )
    pooled, indices = F.max_pool2d(pool, 2, return_indices=True)
    gradient = np.zeros(16)
    gradient[indices.numpy().ravel()] = 1

    def objective(a):
        return float(F.max_pool2d(torch.from_numpy(a.reshape(1, 1, 4, 4)), 2).sum())

    np.testing.assert_allclose(
        finite_difference(objective, pool.numpy().reshape(4, 4)), gradient.reshape(4, 4), atol=1e-7
    )
    tied, tied_index = F.max_pool2d(
        torch.tensor([[[[2.0, 2.0], [1.0, 0.0]]]]), 2, return_indices=True
    )
    assert tied_index.item() == 0
    small = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float64)
    enlarged = F.interpolate(small, scale_factor=2, mode="bilinear", align_corners=False)
    basis = torch.eye(4, dtype=torch.float64).reshape(4, 1, 2, 2)
    matrix = (
        F.interpolate(basis, scale_factor=2, mode="bilinear", align_corners=False)
        .flatten(1)
        .numpy()
        .T
    )
    np.testing.assert_allclose(matrix @ small.numpy().ravel(), enlarged.numpy().ravel(), atol=0)
    symbols = sp.Matrix(sp.symbols("b0:4"))
    symbolic_matrix = sp.Matrix(matrix).applyfunc(sp.nsimplify)
    assert (symbolic_matrix * symbols).jacobian(symbols) == symbolic_matrix
    transpose_gradient = matrix.T @ np.ones(16)
    np.testing.assert_allclose(transpose_gradient, np.full(4, 4.0))
    left, right = torch.arange(1, 5).reshape(1, 1, 2, 2), torch.arange(5, 9).reshape(1, 1, 2, 2)
    merged = torch.cat((left, right), dim=1)
    return {
        "relu": {
            "input": vector.tolist(),
            "output": F.relu(torch.from_numpy(vector)).tolist(),
            "chosen_derivative_at_zero": 0,
        },
        "softplus": {
            "input": sample.tolist(),
            "output": soft.tolist(),
            "smooth_derivative": str(sp.diff(softplus, z)),
            "threshold": 20,
            "initial_bias_normalized_depth": float(soft[0]),
            "initial_bias_depth_m": float(soft[0] * 80),
        },
        "maxpool": {
            "input": pool[0, 0].tolist(),
            "output": pooled[0, 0].tolist(),
            "indices": indices[0, 0].tolist(),
            "unit_upstream_gradient": gradient.reshape(4, 4).tolist(),
            "tie_input": [[2, 2], [1, 0]],
            "tie_index": int(tied_index),
        },
        "bilinear": {
            "input": small[0, 0].tolist(),
            "output": enlarged[0, 0].tolist(),
            "linear_matrix": matrix.tolist(),
            "unit_upstream_gradient": transpose_gradient.reshape(2, 2).tolist(),
        },
        "concat": {
            "left": left.tolist(),
            "right": right.tolist(),
            "output": merged.tolist(),
            "upstream": merged.tolist(),
            "gradient_left": merged[:, :1].tolist(),
            "gradient_right": merged[:, 1:].tolist(),
        },
    }


def residual_and_guidance():
    logits = sp.symbols("a0:3", real=True)
    values = sp.symbols("v0:3", real=True)
    denominator = sum(sp.exp(a) for a in logits)
    weights = [sp.exp(a) / denominator for a in logits]
    local = sum(w * v for w, v in zip(weights, values, strict=True))
    for i in range(3):
        for j in range(3):
            assert (
                sp.simplify(
                    sp.diff(weights[i], logits[j]) - weights[i] * (int(i == j) - weights[j])
                )
                == 0
            )
        assert sp.simplify(sp.diff(local, logits[i]) - weights[i] * (values[i] - local)) == 0
    p, t, b = sp.symbols("p t b", real=True)
    bound = sp.Rational(2, 80)
    correction = bound * sp.tanh((t - p) / bound)
    output = p + sp.tanh(b) * correction
    assert sp.simplify(output.subs(b, 0) - p) == 0
    assert (
        sp.simplify(sp.diff(output, p) - (1 - sp.tanh(b) * (1 - sp.tanh((t - p) / bound) ** 2)))
        == 0
    )
    assert sp.simplify(sp.diff(output, t) - sp.tanh(b) * (1 - sp.tanh((t - p) / bound) ** 2)) == 0
    assert sp.limit(correction, t, sp.oo) == bound
    logit_values = np.array([0.0, np.log(2), np.log(3)])

    def soft(a):
        return np.exp(a - np.max(a)) / np.exp(a - np.max(a)).sum()

    weights_value = soft(logit_values)
    neighbours = np.array([1.0, 2.0, 4.0])
    weighted = float(weights_value @ neighbours)
    expected = weights_value * (neighbours - weighted)
    observed = finite_difference(lambda a: float(soft(a) @ neighbours), logit_values)
    np.testing.assert_allclose(expected, observed, atol=1e-8)
    # Exact masked implementation, including the empty-window branch and denominator floor.
    masked_logits = torch.tensor([[[[0.0]], [[1.0]], [[2.0]]]], dtype=torch.float64)
    valid = torch.tensor([[[[True]], [[False]], [[True]]]])
    u = masked_logits.masked_fill(~valid, -1e4).softmax(1) * valid
    q = u / u.sum(1, keepdim=True).clamp_min(1e-8)
    np.testing.assert_allclose(float(q.sum()), 1)
    empty = masked_logits.masked_fill(torch.ones_like(valid), -1e4).softmax(1) * 0
    assert (empty / empty.sum(1, keepdim=True).clamp_min(1e-8)).count_nonzero() == 0
    # Differentiate the implemented colour-bias and normalization branches symbolically.
    color, neighbour, centre, epsilon = sp.symbols("color neighbour centre epsilon", real=True)
    rho = sp.symbols("rho0:3", real=True)
    biased = [logits[i] - 2 * sp.tanh(color) * rho[i] for i in range(3)]
    normalizer = sum(sp.exp(value) for value in biased)
    color_weights = [sp.exp(value) / normalizer for value in biased]
    color_local = sum(color_weights[i] * values[i] for i in range(3))
    color_gradient = (
        -2
        * (1 - sp.tanh(color) ** 2)
        * sum(color_weights[i] * (values[i] - color_local) * rho[i] for i in range(3))
    )
    assert sp.simplify(sp.diff(color_local, color) - color_gradient) == 0
    distance = (neighbour - centre) ** 2 / (3 * sp.Rational(1, 100))
    assert sp.diff(distance, neighbour) == 2 * (neighbour - centre) / (3 * sp.Rational(1, 100))
    numerators = sp.symbols("n0:3", positive=True)
    total = sum(numerators)
    for i in range(3):
        for j in range(3):
            derivative = int(i == j) / total - numerators[i] / total**2
            assert sp.simplify(sp.diff(numerators[i] / total, numerators[j]) - derivative) == 0
            assert sp.diff(numerators[i] / epsilon, numerators[j]) == int(i == j) / epsilon
    assert sp.simplify(sp.diff(bound * sp.tanh(b), b) - bound * (1 - sp.tanh(b) ** 2)) == 0
    return {
        "additional_symbolic_checks": [
            "colour-bias derivative",
            "RGB squared-distance derivative",
            "quotient Jacobian above denominator floor",
            "constant-floor Jacobian",
            "tanh derivative",
        ],
        "softmax_logits": logit_values.tolist(),
        "softmax_weights": weights_value.tolist(),
        "neighbours": neighbours.tolist(),
        "weighted_value": weighted,
        "gradient_logits": expected.tolist(),
        "masked_weights": q.flatten().tolist(),
        "empty_window_weights": [0.0, 0.0, 0.0],
        "sparse_bound_normalized": str(bound),
        "sparse_bound_m": float(bound * 80),
        "context_derivative_p": str(sp.diff(output, p)),
        "context_derivative_t": str(sp.diff(output, t)),
        "context_derivative_gate": str(sp.diff(output, b)),
        "zero_gate_preserves_prediction": True,
    }


def objective_and_optimizer():
    p = sp.symbols("p0:3", real=True)
    target = [sp.Rational(1, 4), sp.Rational(3, 4), sp.Rational(1, 2)]
    mask = [1, 0, 1]
    objective = sum(m * sp.Abs(a - b) for a, b, m in zip(p, target, mask, strict=True)) / sum(mask)
    at = {p[0]: sp.Rational(1, 2), p[1]: sp.Rational(100), p[2]: sp.Rational(1, 4)}
    gradients = [sp.diff(objective, x).subs(at) for x in p]
    beta1, beta2, g = sp.symbols("beta1 beta2 g", real=True)
    moment = (1 - beta1) * g
    variance = (1 - beta2) * g**2
    assert sp.simplify(moment / (1 - beta1) - g) == 0
    assert sp.simplify(variance / (1 - beta2) - g**2) == 0
    sigma = sp.symbols("sigma", positive=True)
    z = sp.symbols("z", real=True)
    density = sp.exp(-z * z / (2 * sigma * sigma)) / (sp.sqrt(2 * sp.pi) * sigma)
    second = sp.integrate(z * z * density, (z, 0, sp.oo))
    assert sp.simplify(second - sigma * sigma / 2) == 0
    fan_in, var_w, q = sp.symbols("fan_in var_w q", positive=True)
    he = sp.solve(sp.Eq(fan_in * var_w * q / 2, q), var_w)[0]
    schedule = 3e-6 + (3e-5 - 3e-6) * (1 + np.cos(np.pi * np.arange(11) / 10)) / 2
    return {
        "loss_example": {
            "prediction": [0.5, 100.0, 0.25],
            "target": [0.25, 0.75, 0.5],
            "mask": mask,
            "loss": float(objective.subs(at)),
            "gradient": [float(v) for v in gradients],
        },
        "relu_gaussian_second_moment": str(second),
        "he_variance": str(he),
        "adam_first_corrected_moment": str(sp.simplify(moment / (1 - beta1))),
        "adam_first_corrected_second_moment": str(sp.simplify(variance / (1 - beta2))),
        "adam_numeric_update_executed": False,
        "learning_rates_before_epochs": schedule[:10].tolist(),
        "learning_rate_after_last_scheduler_step": float(schedule[10]),
    }


def geometry_and_metrics():
    X, Y, Z, fx, fy, cx, cy, left, top = sp.symbols(
        "X Y Z fx fy cx cy left top", real=True, nonzero=True
    )
    K = sp.Matrix([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    crop = sp.Matrix([[1, 0, -left], [0, 1, -top], [0, 0, 1]])
    projected = K * sp.Matrix([X, Y, Z])
    new = crop * projected
    assert sp.simplify(new[0] / new[2] - (fx * X / Z + cx - left)) == 0
    assert sp.simplify(new[1] / new[2] - (fy * Y / Z + cy - top)) == 0
    assert sp.simplify((fx * X / Z + cx - cx) * Z / fx - X) == 0
    matrix = np.array([[2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]])
    point = np.array([[1.0, 2.0, 4.0]])
    uv, depth = project(point, matrix)
    ray = np.linalg.inv(matrix) @ np.r_[uv[0], 1]
    np.testing.assert_allclose(ray * depth[0], point[0])
    collision = rasterize(
        np.array([[1.0, 1.0], [1.0, 1.0], [2.0, 1.0]]), np.array([5.0, 3.0, 4.0]), (3, 4)
    )
    assert collision[1, 1] == 3
    prediction = np.array([2.0, 4.0, 8.0])
    target = np.array([1.0, 5.0, 10.0])
    error = prediction - target
    inverse = 1000 / prediction - 1000 / target
    return {
        "crop_matrix": str(crop * K),
        "point": point.tolist(),
        "K": matrix.tolist(),
        "projection": uv.tolist(),
        "backprojection": (ray * depth[0]).tolist(),
        "zbuffer": collision.tolist(),
        "example_cropped_K": transformed_intrinsics(matrix, crop=(1, 1)).tolist(),
        "metrics_example": {
            "prediction_m": prediction.tolist(),
            "target_m": target.tolist(),
            "mae_m": float(np.mean(np.abs(error))),
            "rmse_m": float(np.sqrt(np.mean(error**2))),
            "imae_per_km": float(np.mean(np.abs(inverse))),
            "irmse_per_km": float(np.sqrt(np.mean(inverse**2))),
        },
    }


def architecture():
    torch.manual_seed(0)
    model = build_model("m0", "sparse_residual", train_backbone=True).eval()
    layers = []
    handles = []

    def hook(name):
        def capture(module, inputs, output):
            before = module.in_channels
            after = module.out_channels
            kh, kw = module.kernel_size
            expected = int(sp.Integer(after) * (before * kh * kw + 1))
            assert expected == sum(p.numel() for p in module.parameters())
            layers.append(
                {
                    "name": name,
                    "input": list(inputs[0].shape),
                    "output": list(output.shape),
                    "kernel": [kh, kw],
                    "parameters": expected,
                    "macs": int(np.prod(output.shape) * before * kh * kw),
                }
            )

        return capture

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(hook(name)))
    image = torch.zeros(1, 3, 176, 608)
    depth = torch.zeros(1, 1, 176, 608)
    model(image, depth, depth)
    for handle in handles:
        handle.remove()
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters == 628472
    base = sum(p.numel() for p in model.base.parameters())
    assert sum(row["parameters"] for row in layers) + 2 == parameters
    grouped = {
        name: sum(p.numel() for p in module.parameters()) for name, module in model.named_children()
    }
    grouped.update({"color_strength": 1, "context_color_strength": 1})
    assert sum(grouped.values()) == parameters
    return {
        "parameters": parameters,
        "base_parameters": base,
        "corrector_parameters": parameters - base,
        "conv_layers": len(layers),
        "conv_macs_crop_batch_1": sum(row["macs"] for row in layers),
        "groups": grouped,
        "layers": layers,
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    result = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sympy": sp.__version__,
            "torch": torch.__version__,
        },
        "finite_difference_epsilon": 1e-6,
        "assumptions": [
            "CPU forward, symbolic differentiation and finite differences only",
            "No autograd backward, optimizer steps or model training",
            "Finite differences avoid nondifferentiable points; "
            "pooling ties are treated separately",
            "Arrays and numerical examples are float64 unless architecture inspection uses float32",
        ],
        "convolution": convolution(),
        "layers": elementary_layers(),
        "guidance": residual_and_guidance(),
        "training_equations": objective_and_optimizer(),
        "geometry": geometry_and_metrics(),
        "architecture": architecture(),
    }
    output = Path("outputs/report-evidence")
    write_json(output / "math-checks.json", result)
    lines = ["| Шар | Канали | Вихід при crop 176×608, B=1 | Параметри |", "|---|---|---|---:|"]
    for row in result["architecture"]["layers"]:
        lines.append(
            f"| `{row['name']}` | {row['input'][1]}→{row['output'][1]} | "
            f"{'×'.join(map(str, row['output']))} | {row['parameters']} |"
        )
    lines += [
        "",
        "Два додаткові скалярні параметри: `color_strength`, `context_color_strength`.",
        "",
    ]
    (output / "layers.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                "checks_saved": str(output / "math-checks.json"),
                "parameters": result["architecture"]["parameters"],
                "conv_layers": result["architecture"]["conv_layers"],
                "convolution_fd_max_error": result["convolution"]["finite_difference_max_error"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
