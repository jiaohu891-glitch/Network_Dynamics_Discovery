"""Evaluate one-dimensional network equations on saved test trajectories."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp


X_I, X_J = sp.symbols("x0 x1")
ALIASES = {
    "x0": X_I, "X0": X_I, "x_1_0": X_I,
    "x1": X_J, "X1": X_J, "x_2_0": X_J,
}
for name in ("sin", "cos", "tan", "sinh", "cosh", "tanh", "exp", "log", "sqrt", "Abs"):
    ALIASES[name.upper()] = getattr(sp, name)


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def compile_equation(text, variables):
    expr = sp.sympify(str(text).strip(), locals=ALIASES)
    unexpected = expr.free_symbols.difference(variables)
    if unexpected:
        raise ValueError("unexpected variables in {!r}: {}".format(text, unexpected))
    return sp.lambdify(variables, expr, modules="numpy")


def total_derivative(states, adjacency, f_text, g_text):
    sender, receiver = adjacency[:2].astype(np.intp)
    weights = adjacency[2] if adjacency.shape[0] == 3 else 1.0
    f = compile_equation(f_text, (X_I,))
    g = compile_equation(g_text, (X_I, X_J))
    node_terms = np.asarray(f(states), dtype=np.float64)
    derivative = np.broadcast_to(node_terms, states.shape).copy()
    edge_shape = (states.shape[0], len(receiver))
    edge_terms = np.asarray(g(states[:, receiver], states[:, sender]), dtype=np.float64)
    edge_terms = np.broadcast_to(edge_terms, edge_shape) * weights
    np.add.at(derivative, (slice(None), receiver), edge_terms)
    return derivative


def metrics(true, predicted):
    if not np.all(np.isfinite(true)) or not np.all(np.isfinite(predicted)):
        raise ValueError("non-finite true or predicted derivative")
    residual = predicted - true
    sse = np.sum(residual ** 2)
    sst = np.sum((true - true.mean()) ** 2)
    return {
        "r2": 1.0 - sse / sst if sst > 0 else np.nan,
        "rmse": np.sqrt(sse / true.size),
        "mae": np.mean(np.abs(residual)),
        "n_points": true.size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equations", required=True, type=Path)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--batch-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("no_constopt_derivative_metrics.csv"))
    args = parser.parse_args()

    equations = pd.read_csv(args.equations)
    truth = pd.read_csv(args.truth)
    if equations.empty or equations["source_row"].duplicated().any():
        raise ValueError("equations CSV must have at least one unique source_row")

    results = []
    all_true, all_predicted = [], []
    for row in equations.itertuples(index=False):
        index = int(row.source_row)
        if not 0 <= index < len(truth):
            raise ValueError("source_row {} is outside the truth CSV".format(index))
        reference = truth.iloc[index]
        if str(row.eq_type).strip() != str(reference["eq_type"]).strip():
            raise ValueError("source_row {}: eq_type differs from truth CSV".format(index))

        batch_path = args.batch_dir / "test_data_on_test_row_{:05d}.pickle".format(index)
        with batch_path.open("rb") as handle:
            batch = pickle.load(handle)
        if int(batch.get("source_row", index)) != index:
            raise ValueError("{}: source_row mismatch".format(batch_path))
        states = as_numpy(batch["obs_state"]).astype(np.float64)
        adjacency = as_numpy(batch["adj"])
        if states.ndim != 3 or states.shape[-1] != 1:
            raise ValueError("{}: expected obs_state shaped [T, N, 1]".format(batch_path))
        if adjacency.ndim != 2 or adjacency.shape[0] not in (2, 3):
            raise ValueError("{}: expected two edge-index rows and optional weights".format(batch_path))
        states = states[..., 0]
        try:
            true = total_derivative(states, adjacency, reference["f_eq_str_0"], reference["g_eq_str_0"])
            predicted = total_derivative(states, adjacency, row.f_eq, row.g_eq)
            scores = metrics(true, predicted)
        except Exception as exc:
            raise ValueError("source_row {} ({}): {}".format(index, row.eq_type, exc)) from exc
        results.append(dict(source_row=index, eq_type=row.eq_type, **scores))
        all_true.append(true.ravel())
        all_predicted.append(predicted.ravel())

    overall = metrics(np.concatenate(all_true), np.concatenate(all_predicted))
    results.append(dict(source_row="", eq_type="ALL", **overall))
    pd.DataFrame(results).to_csv(args.output, index=False, encoding="utf-8-sig")
    print("Overall:", overall)
    print("Saved:", args.output.resolve())


if __name__ == "__main__":
    main()
