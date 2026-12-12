"""Tests for environment setup, config inheritance, seeding, and benchmark metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from fsilp.common.benchmark import (
    QUANTITIES,
    check_in_band,
    fsi2_primary_band,
    load_benchmark,
    periodic_stats,
)
from fsilp.common.config import apply_overrides, deep_merge, load_config, save_run_config
from fsilp.common.seeding import set_seed


def test_environment_real_petsc_and_packages():
    import dolfinx
    import gmsh
    import pyamg
    import scipy
    import torch
    from petsc4py import PETSc

    assert np.issubdtype(PETSc.ScalarType, np.floating), (
        f"Expected real PETSc scalar type for SPD pressure solves, got {PETSc.ScalarType}"
    )
    assert dolfinx.__version__
    assert gmsh.__version__
    assert pyamg.__version__
    assert scipy.__version__
    assert torch.__version__


def test_config_inheritance_overrides_and_provenance(tmp_path: Path):
    base = tmp_path / "base.yaml"
    child = tmp_path / "child.yaml"
    base.write_text(yaml.safe_dump({"a": 1, "nested": {"x": 10, "y": 20}}))
    child.write_text(yaml.safe_dump({"defaults": ["base.yaml"], "nested": {"y": 99}, "b": 2}))

    cfg = load_config(child, overrides=["nested.z=3.5", "a=42"])
    assert cfg == {"a": 42, "b": 2, "nested": {"x": 10, "y": 99, "z": 3.5}}

    out_dir = save_run_config(cfg, tmp_path / "run_001")
    assert (out_dir / "config.resolved.yaml").exists()
    meta = json.loads((out_dir / "metadata.json").read_text())
    assert meta["versions"]["dolfinx"] is not None
    assert meta["versions"]["torch"] is not None


def test_deep_merge_does_not_mutate_inputs():
    a = {"k": {"x": 1}}
    b = {"k": {"y": 2}}
    c = deep_merge(a, b)
    c["k"]["x"] = 999
    assert a["k"]["x"] == 1
    assert apply_overrides(a, ["k.x=5"])["k"]["x"] == 5
    assert a["k"]["x"] == 1


def test_seeding_determinism():
    import torch

    g1 = set_seed(1234)
    v1 = (g1.random(5), np.random.rand(5), torch.rand(5))  # noqa: NPY002
    g2 = set_seed(1234)
    v2 = (g2.random(5), np.random.rand(5), torch.rand(5))  # noqa: NPY002
    assert np.allclose(v1[0], v2[0])
    assert np.allclose(v1[1], v2[1])
    assert torch.allclose(v1[2], v2[2])


def test_periodic_stats_recovers_exact_mean_amp_freq():
    t = np.linspace(0.0, 10.0, 20001)
    mean_true, amp_true, freq_true = 1.23, 80.6, 2.0
    y = mean_true + amp_true * np.sin(2.0 * np.pi * freq_true * t + 0.4)
    st = periodic_stats(t, y, t_start=2.0)
    assert st.n_periods >= 10
    assert st.mean == pytest.approx(mean_true, abs=1e-3)
    assert st.amplitude == pytest.approx(amp_true, abs=1e-3)
    assert st.freq_period == pytest.approx(freq_true, rel=1e-4)
    assert st.freq_fft == pytest.approx(freq_true, rel=2e-3)


def test_benchmark_yaml_and_fsi2_primary_band():
    bench = load_benchmark()
    assert bench["geometry"]["L"] == 2.5
    assert bench["geometry"]["H"] == 0.41
    assert bench["cases"]["FSI2"]["rho_s"] == 1.0e4
    assert bench["cases"]["FSI2"]["Ubar"] == 1.0
    assert "2D-1" in bench["schaefer_turek_1996"]

    band = fsi2_primary_band(bench)
    ref = bench["reference"]["FSI2"]
    for q in QUANTITIES:
        assert check_in_band(ref[q][0], band[q]["mean"])
        assert check_in_band(ref[q][1], band[q]["amplitude"])
        assert check_in_band(ref[q][2], band[q]["freq"])
