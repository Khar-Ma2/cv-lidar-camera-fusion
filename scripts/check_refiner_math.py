"""Symbolically verify residual initialization and spatial-refinement derivatives."""

import json

import sympy as sp

from fusion3d.data.prepare import write_json

base, z, gate = sp.symbols("base z gate", real=True)
logits = sp.symbols("a0:3", real=True)
neighbours = sp.symbols("n0:3", real=True)
weights = [sp.exp(a) / sum(sp.exp(v) for v in logits) for a in logits]
local = sum(w * n for w, n in zip(weights, neighbours, strict=True))
residual = base + sp.Rational(2, 80) * sp.tanh(z)
guided = residual + sp.tanh(gate) * (local - base)
assert sp.simplify(residual.subs(z, 0) - base) == 0
assert sp.simplify(guided.subs({z: 0, gate: 0}) - base) == 0
assert sp.diff(residual, z).subs(z, 0) == sp.Rational(1, 40)
for index, a in enumerate(logits):
    expected = sp.tanh(gate) * weights[index] * (neighbours[index] - local)
    assert sp.simplify(sp.diff(guided, a) - expected) == 0
assert sp.simplify(sp.diff(guided, gate).subs(gate, 0) - (local - base)) == 0
report = {
    "assumptions": [
        "Depth normalized by 80 metres; additive correction bounded by 2 metres",
        "Three neighbours illustrate the same softmax identity used with nine neighbours",
        "Derivatives are for positive unclamped output; clamp gives zero derivative below zero",
        "The zero-initialized correction equals a positive base depth exactly",
        "No autograd backward, optimizer steps or training executed",
    ],
    "residual": str(residual),
    "guided": str(guided),
    "residual_derivative_z": str(sp.diff(residual, z)),
    "guided_derivative_gate": str(sp.diff(guided, gate)),
    "softmax_derivative_rule": "tanh(gate) * weight_j * (neighbour_j - local)",
    "initial_residual_derivative_z": str(sp.diff(residual, z).subs(z, 0)),
    "initial_output_equals_base": True,
}
color = sp.symbols("color", real=True)
distances = sp.symbols("d0:3", nonnegative=True)
biased = [a - 2 * sp.tanh(color) * d for a, d in zip(logits, distances, strict=True)]
color_weights = [sp.exp(a) / sum(sp.exp(v) for v in biased) for a in biased]
color_local = sum(w * n for w, n in zip(color_weights, neighbours, strict=True))
mean_distance = sum(w * d for w, d in zip(weights, distances, strict=True))
expected = -2 * sum(
    w * n * (d - mean_distance) for w, n, d in zip(weights, neighbours, distances, strict=True)
)
assert sp.simplify(sp.diff(color_local, color).subs(color, 0) - expected) == 0
report["color_bias_initial_output_preserved"] = sp.simplify(color_local.subs(color, 0) - local) == 0
report["color_bias_initial_derivative"] = str(expected)
context_gate, correction = sp.symbols("context_gate correction", real=True)
context_output = base + sp.tanh(context_gate) * correction
assert sp.simplify(context_output.subs(context_gate, 0) - base) == 0
assert sp.diff(context_output, context_gate).subs(context_gate, 0) == correction
bound, local_depth = sp.Rational(2, 80), sp.symbols("local_depth", real=True)
sparse_correction = bound * sp.tanh((local_depth - base) / bound)
assert sp.limit(sparse_correction, local_depth, sp.oo) == bound
assert sp.limit(sparse_correction, local_depth, -sp.oo) == -bound
report["context_zero_gate_preserves_source"] = True
report["context_initial_gate_derivative"] = str(correction)
report["sparse_correction_bound_normalized"] = str(bound)
report["sparse_correction"] = str(sparse_correction)
report["sparse_empty_windows"] = "Validity indicator multiplies the correction by zero"
write_json("outputs/refiner-math-checks.json", report)
print(json.dumps(report, indent=2))
