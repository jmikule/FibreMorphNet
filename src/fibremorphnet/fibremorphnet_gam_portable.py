"""Load the numerical G1 parameters and construct the fitted spline bases.

Only fitted knots, spline coefficients, regression coefficients and PCA arrays
are stored. SciPy BSpline objects are built through the public constructor in
the running environment, using constant extrapolation outside the fitted domain.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

STORAGE_FORMAT = "FIBREMORPHNET_G1_NUMERIC_NPZ_v1"
CONTEXT_NAMES = ("aM", "log_rhoM", "S2", "PC1")


class FrozenSplineBasis:
    """The fitted one-feature, constant-extrapolation basis used by this G1."""

    def __init__(self, knots, coefficients, specification):
        t = np.array(knots, dtype=np.float64, copy=True)
        c = np.array(coefficients, dtype=np.float64, copy=True)
        degree = int(specification["degree"])
        if (specification["extrapolation"] != "constant"
                or specification["include_bias"] is not False
                or specification["axis"] != 0
                or specification["n_features_in"] != 1 or degree != 3):
            raise ValueError("Unexpected frozen G1 spline specification")
        if (t.ndim != 1 or c.ndim != 2 or not np.isfinite(t).all()
                or not np.isfinite(c).all() or np.any(np.diff(t) < 0)
                or c.shape != (len(t)-degree-1, len(t)-degree-1)
                or c.shape[1]-1 != int(specification["n_features_out"])):
            raise ValueError("Invalid frozen G1 knots or spline coefficients")
        self.xmin = float(t[degree])
        self.xmax = float(t[-degree-1])
        if not self.xmin < self.xmax:
            raise ValueError("Empty frozen spline domain")
        self.n_features_out_ = int(specification["n_features_out"])
        # Construct the fitted basis with the public SciPy interface.
        self._spline = BSpline(t, c, degree, extrapolate=False, axis=0)

    def transform(self, values):
        x = np.asarray(values, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 1 or not np.isfinite(x).all():
            raise ValueError("G1 spline input must be a finite one-column array")
        # Constant extrapolation evaluates the basis at the nearest domain edge.
        evaluation_x = np.clip(x[:, 0], self.xmin, self.xmax)
        basis = np.asarray(self._spline(evaluation_x), dtype=np.float64)
        return basis[:, :-1]  # Omit the final basis column: include_bias=False.


def load_portable_g1_model(path: Path) -> dict:
    """Read numeric arrays only; no pickle, sklearn or joblib is needed."""
    names = ("d_main", *("ctx_"+name for name in CONTEXT_NAMES))
    required = {"metadata_json", "beta", "pca_mean", "pca_component"}
    required.update(name+suffix for name in names
                    for suffix in ("_knots", "_coefficients"))
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != required:
            raise ValueError("Unexpected portable G1 model array layout")
        metadata = json.loads(str(archive["metadata_json"].item()))
        if (metadata.get("storage_format") != STORAGE_FORMAT
                or set(metadata.get("transformers", {})) != set(names)):
            raise ValueError("Unsupported portable G1 storage format")
        arrays = {name: np.array(archive[name], dtype=np.float64, copy=True)
                  for name in ("beta", "pca_mean", "pca_component")}
        for name, shape in (("beta", (30,)), ("pca_mean", (50,)), ("pca_component", (50,))):
            if arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
                raise ValueError(f"Invalid portable G1 {name}")
        bases = {name: FrozenSplineBasis(
            archive[name+"_knots"], archive[name+"_coefficients"],
            metadata["transformers"][name]) for name in names}
    g1 = dict(metadata["G1"])
    g1.update(arrays)
    g1["d_main"] = bases["d_main"]
    g1["ctx_main"] = {name: bases["ctx_"+name] for name in CONTEXT_NAMES}
    if (g1.get("active_main") != list(CONTEXT_NAMES)
            or bases["d_main"].n_features_out_ != 9
            or any(bases["ctx_"+name].n_features_out_ != 5 for name in CONTEXT_NAMES)):
        raise ValueError("G1 design must contain 30 coefficients")
    model = {key: value for key, value in metadata.items()
             if key not in ("G1", "transformers")}
    model["G1"] = g1
    return model
