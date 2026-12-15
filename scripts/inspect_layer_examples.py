"""Save small CPU forward references for the author's independent layer implementations."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fusion3d.data.prepare import sha256, write_json
from fusion3d.models.unet import DepthUNet


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float64, device="cpu")


def example(inputs, output, **settings):
    return {
        "inputs": {name: np.asarray(value).tolist() for name, value in inputs.items()},
        "input_shapes": {name: list(np.shape(value)) for name, value in inputs.items()},
        "expected_output": output.tolist(),
        "output_shape": list(output.shape),
        "settings": settings,
    }


def references():
    x = np.arange(16, dtype=np.float64).reshape(1, 1, 4, 4)
    weight3 = np.arange(9, dtype=np.float64).reshape(1, 1, 3, 3)
    weight1 = np.array([[[[2.0]]]])
    bias = np.array([0.5])
    activations = np.array([-50.0, -3.0, 0.0, 2.0, 50.0])
    ties = np.full((1, 1, 2, 2), 0.5)
    small = np.array([[[[1.0, 2.0], [3.0, 4.0]]]])
    prediction = np.array([[[[1.0, 2.0, 3.0, 4.0]]]])
    target = np.array([[[[1.0, 4.0, 9.0, 2.0]]]])
    mask = np.array([[[[True, True, False, True]]]])
    skip = -small
    cases = {}
    for size, weight in ((1, weight1), (3, weight3)):
        cases[f"conv{size}x{size}"] = example(
            {"x": x, "W": weight, "b": bias},
            F.conv2d(tensor(x), tensor(weight), tensor(bias), padding=size // 2),
            stride=1,
            padding=size // 2,
            operation="PyTorch cross-correlation, not flipped-kernel convolution",
        )
    cases["relu"] = example({"x": activations}, F.relu(tensor(activations)))
    cases["softplus"] = example(
        {"x": activations}, F.softplus(tensor(activations)), beta=1, threshold=20
    )
    cases["maxpool2x2"] = example({"x": x}, F.max_pool2d(tensor(x), 2), stride=2)
    cases["maxpool_equal_values"] = example({"x": ties}, F.max_pool2d(tensor(ties), 2), stride=2)
    cases["upsample_bilinear2x"] = example(
        {"x": small},
        F.interpolate(tensor(small), scale_factor=2, mode="bilinear", align_corners=False),
        align_corners=False,
        scale_factor=2,
    )
    cases["concat_skip"] = example(
        {"decoder": small, "skip": skip}, torch.cat([tensor(small), tensor(skip)], dim=1), dim=1
    )
    cases["masked_l1"] = example(
        {"prediction": prediction, "target": target, "mask": mask},
        (tensor(prediction)[mask] - tensor(target)[mask]).abs().mean(),
        reduction="mean over selected pixels only",
    )
    return cases


def model_shapes(variant):
    model = DepthUNet(variant).double().eval()
    layers, handles = [], []

    def capture(name):
        def hook(module, inputs, output):
            layers.append(
                {
                    "name": name,
                    "operation": type(module).__name__,
                    "input_shape": list(inputs[0].shape),
                    "output_shape": list(output.shape),
                    "parameters": sum(value.numel() for value in module.parameters()),
                }
            )

        return hook

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.ReLU)):
            handles.append(module.register_forward_hook(capture(name)))
    try:
        image = torch.zeros((1, 3, 16, 24), dtype=torch.float64)
        sparse = torch.zeros((1, 1, 16, 24), dtype=torch.float64)
        output = model(image, sparse, torch.zeros_like(sparse))
    finally:
        for handle in handles:
            handle.remove()
    return {
        "layers": layers,
        "output_shape": list(output.shape),
        "parameters": sum(value.numel() for value in model.parameters()),
        "note": (
            "Hooks list Conv2d/ReLU; functional pooling, resize, concat and Softplus are in unet.py"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/author-examples/forward.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    with torch.inference_mode():
        result = {
            "purpose": (
                "Forward references only; not an author implementation or gradient verification"
            ),
            "dtype": "float64",
            "device": "cpu",
            "torch": torch.__version__,
            "numpy": np.__version__,
            "seed": 0,
            "script_sha256": sha256(__file__),
            "model_source_sha256": sha256(Path("src/fusion3d/models/unet.py")),
            "cases": references(),
            "model_shapes": {variant: model_shapes(variant) for variant in ("m0", "m1")},
        }
    write_json(args.output, result)
    print(f"Saved CPU forward examples and actual model shapes: {args.output}")


if __name__ == "__main__":
    main()
