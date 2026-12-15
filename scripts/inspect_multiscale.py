"""Record parameter counts and CPU forward checks without building an autograd graph."""

import argparse

import torch

from fusion3d.data.prepare import write_json
from fusion3d.models.multiscale import build_model


@torch.inference_mode()
def inspect():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    inputs = (torch.rand(1, 3, 176, 608), torch.rand(1, 1, 176, 608), torch.ones(1, 1, 176, 608))
    report = {"device": "cpu", "gradients_enabled": torch.is_grad_enabled(), "models": {}}
    for variant in ("rgb", "m1", "m0"):
        model = build_model(variant, "multiscale").eval()
        shapes = []
        for shape in ((176, 608), (352, 1216)):
            image = torch.zeros(1, 3, *shape)
            sparse = torch.zeros(1, 1, *shape)
            prediction = model(image, sparse, sparse)
            assert prediction.shape == sparse.shape and torch.isfinite(prediction).all()
            shapes.append(list(prediction.shape))
        prediction = model(*inputs)
        if variant == "rgb":
            isolated = model(inputs[0], None, None)
        elif variant == "m1":
            isolated = model(None, inputs[1], inputs[2])
        else:
            isolated = prediction
            assert not torch.equal(prediction, model(inputs[0] * 0, inputs[1], inputs[2]))
            assert not torch.equal(prediction, model(inputs[0], inputs[1] * 0, inputs[2] * 0))
        torch.testing.assert_close(prediction, isolated, rtol=0, atol=0)
        report["models"][variant] = {
            "parameters": sum(p.numel() for p in model.parameters()),
            "forward_shapes": shapes,
            "modality_isolation": "passed",
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/kitti-multiscale-architecture.json")
    args = parser.parse_args()
    report = inspect()
    write_json(args.output, report)
    print(report)
