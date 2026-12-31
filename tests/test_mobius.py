"""Tests for the standalone cybr-mobius package powered by cybr-grass."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import cybr_grass
import cybr_mobius
from cybr_mobius import cli


def test_public_imports_without_path_hacks() -> None:
    assert Path(cybr_grass.__file__).is_file()
    assert cybr_mobius.__version__ == "0.1.0"
    assert len(cybr_mobius.LOOKDEV_SHOTS) == 6
    assert callable(cybr_mobius.export_mobius_preview_ply)
    assert callable(cybr_mobius.resolve_adapter_exe)


def test_mobius_core_watertight_two_manifold() -> None:
    core = cli._build_mobius_core(n_u=64)
    pts = core["positions_mm"]
    nrms = core["normals"]
    idx = core["indices"].reshape(-1, 3)
    assert np.all(np.isfinite(pts))
    assert np.all(np.isfinite(nrms))
    assert len(idx) == 64 * 20 * 2
    norms = np.linalg.norm(nrms, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    edge_counts: dict[tuple[int, int], int] = {}
    for a, b, c in idx.tolist():
        for ea, eb in ((a, b), (b, c), (c, a)):
            key = (ea, eb) if ea < eb else (eb, ea)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    assert all(cnt == 2 for cnt in edge_counts.values())


def test_obsidian_rotunda_normals_valid() -> None:
    rotunda, softboxes = cli._build_obsidian_rotunda()
    assert np.all(np.isfinite(rotunda["positions_mm"]))
    assert np.all(np.isfinite(rotunda["normals"]))
    assert np.all(np.isfinite(softboxes["positions_mm"]))
    # Softbox radiating bottom faces point downward ([0, -1, 0]).
    assert float(np.min(softboxes["normals"][:, 1])) < -0.99


def test_mobius_fibers_ode_invariants() -> None:
    fib = cli._build_mobius_fibers(seed=6209)
    n_tot = cli.N_TOTAL
    q_t = np.zeros(n_tot, dtype=np.float64)
    q_w = np.zeros(n_tot, dtype=np.float64)
    u_nodes = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    s_profile = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.28

    xyzt, arc_err, core_pen, floor_pen, min_y_mm = cli._eval_ode_frame(
        fib, q_t, q_w, 2.25, u_nodes, s_profile
    )
    assert xyzt.shape == (n_tot, 12, 4)
    assert np.all(np.isfinite(xyzt))
    assert arc_err < 1.0e-10
    assert core_pen == 0.0
    assert floor_pen == 0.0
    assert min_y_mm > 80.0


def test_all_six_cameras_valid_and_clear() -> None:
    for shot in cli.LOOKDEV_SHOTS:
        for u in (0.0, 0.5, 1.0):
            pos, tgt, focal, fstop, fdist, env_int, ev = cli._camera_for_channel(
                shot, u, 2.5 + u * 5.0, 2.2 + u * 4.0
            )
            assert all(math.isfinite(x) for x in (*pos, *tgt, focal, fstop, fdist, env_int, ev))
            assert pos[1] >= 0.35
            assert math.dist(pos, tgt) > 0.5
            assert focal >= 18.0 and fstop >= 1.2


def test_export_mobius_preview_ply(tmp_path: Path) -> None:
    out_ply = tmp_path / "mobius.ply"
    written = cli.export_mobius_preview_ply(out_ply, n_u=64, max_fibers=512)
    assert written == out_ply
    assert out_ply.is_file()
    raw = out_ply.read_bytes()
    assert raw.startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert b"element vertex " in raw
    assert b"element face " in raw
    assert len(raw) > 10_000
