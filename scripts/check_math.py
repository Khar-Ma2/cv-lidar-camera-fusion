"""Recompute architecture counts and symbolic checks without training."""

import argparse
import json
from pathlib import Path

import sympy as sp


def calculations():
    layers = [
        (5, 16, 3, 1),
        (16, 16, 3, 1),
        (16, 32, 3, 2),
        (32, 32, 3, 2),
        (32, 64, 3, 4),
        (64, 64, 3, 4),
        (64, 128, 3, 8),
        (128, 128, 3, 8),
        (192, 64, 3, 4),
        (64, 64, 3, 4),
        (96, 32, 3, 2),
        (32, 32, 3, 2),
        (48, 16, 3, 1),
        (16, 16, 3, 1),
        (16, 1, 1, 1),
    ]
    height, width = sp.Integer(352), sp.Integer(1216)
    parameters, macs = sp.Integer(0), sp.Integer(0)
    for inputs, outputs, kernel, downsample in layers:
        parameters += sp.Integer(kernel) ** 2 * inputs * outputs + outputs
        macs += height * width / downsample**2 * kernel**2 * inputs * outputs
    z = sp.Symbol("z", real=True)
    softplus = sp.log(1 + sp.exp(z))
    sigmoid = 1 / (1 + sp.exp(-z))
    assert sp.simplify(sp.diff(softplus, z) - sigmoid) == 0
    x, y, depth, fx, fy, cx, cy = sp.symbols("X Y Z fx fy cx cy", nonzero=True)
    u, v = fx * x / depth + cx, fy * y / depth + cy
    assert sp.simplify((u - cx) * depth / fx - x) == 0
    assert sp.simplify((v - cy) * depth / fy - y) == 0
    tx, ty, tz, skew = sp.symbols("tx ty tz skew", real=True)
    K = sp.Matrix([[fx, skew, cx], [0, fy, cy], [0, 0, 1]])
    offset = sp.Matrix([tx, ty, tz])
    point = sp.Matrix([x, y, depth])
    P = K.row_join(K * offset)
    assert sp.simplify(P * point.col_join(sp.ones(1, 1)) - K * (point + offset)) == sp.zeros(3, 1)
    crop_macs_with_backward = macs * sp.Rational(176 * 608, 352 * 1216) * 3
    training_macs = crop_macs_with_backward * 307 * 30
    budget, rate = sp.Rational(20), sp.Rational(36, 100)
    return {
        "parameters_m0": int(parameters),
        "parameters_m1": int(parameters - sp.Integer(3) ** 2 * 3 * 16),
        "forward_macs_full_frame": int(macs),
        "estimated_crop_macs_with_backward_factor_3": int(crop_macs_with_backward),
        "estimated_batch_4_macs_with_backward": int(crop_macs_with_backward * 4),
        "estimated_training_macs_307_frames_30_epochs": int(training_macs),
        "estimated_training_minutes_at_50_gmac_per_second": float(
            training_macs / (50 * 10**9 * 60)
        ),
        "estimated_training_minutes_at_100_gmac_per_second": float(
            training_macs / (100 * 10**9 * 60)
        ),
        "softplus_derivative": str(sp.diff(softplus, z)),
        "pinhole_round_trip": True,
        "projection_camera_origin_shift": True,
        "rental_hours_without_other_charges": str(budget / rate),
        "rental_rate_usd_per_hour_user_estimate": str(rate),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(calculations(), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
