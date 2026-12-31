"""Standalone V4 Cybernetic Fiber-Optic Mobius Strip showcase powered by cybr-grass.

Pulls geometry, physics, motion-design, sound, and export primitives directly from
the installed ``cybr-grass`` package with zero hardcoded repo paths. Supports:

  - Pure standalone binary ``.ply`` preview export (no ``cybrvybe-engine`` needed)
  - Full 360-frame 72 Hz elastic ODE & studio asset baking (``--bake-only``)
  - Optional CybrVybe RT + DLSS 4.5 Ray Reconstruction rendering (``--adapter``)

By default ``--cut cinema`` renders only the flagship 6-shot Cinema Director's Cut
in a single GPU pass; pass ``--cut both`` to also render the ``Breath-Intercept``
darkroom collage cut.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import cybr_grass
from cybr_grass import (
    apply_cinema_halation,
    compose_intercept_frame,
    encode_muxed_video,
    export_ply,
    intercept_burn_cues,
    pack_cybrvybe_nodes,
    pchip_speed_ramp,
    project_world_to_screen,
    ring_indices,
    synthesize_mobius_soundtrack,
    unit,
)
from cybr_grass.export import CYBRVYBE_META_BASE, _CHUNK_HEADER, _CYBRVYBE_TOTAL_SLOTS, _write_chunk

STAGE_VERSION = 3
SCALE = 0.008
ORIGIN_X = 48.0
ORIGIN = np.array([ORIGIN_X, 0.0, 0.0], dtype=np.float32)
FPS = 24
DURATION_S = 15.0
TOTAL_FRAMES = int(round(FPS * DURATION_S))  # 360
PREROLL_FRAMES = 6
INTERCEPT_W, INTERCEPT_H = 960, 540
INTERCEPT_ACTIVE_F0 = 36
INTERCEPT_ACTIVE_F1 = 330  # Covers all Breath-Intercept fragments (1.55..13.55s)

# Shared closed-form Mobius geometry & wave constants (mirrored in film_grass.cpp:updateMobiusLights).
MOBIUS_R_MM = 235.0          # 1.88 m world radius
MOBIUS_W_MM = 64.0           # 0.512 m half-width
MOBIUS_BED_H_MM = 6.2        # recessed flat titanium fiber bed
MOBIUS_RAIL_H_MM = 9.2       # raised beveled outer flanges
MOBIUS_RAIL_IN_MM = 57.5     # inner face of raised rail
MOBIUS_CHAMFER_MM = 1.6      # crisp outer rail bevel
MOBIUS_PAD_MM = 8.5          # keeps fibers strictly inside [-55.5, +55.5] inside raised dual rails
MOBIUS_CENTER_Y_MM = 315.0   # 2.52 m world hover height
MOBIUS_TILT_X_RAD = math.radians(24.0)
MOBIUS_CT = math.cos(MOBIUS_TILT_X_RAD)
MOBIUS_ST = math.sin(MOBIUS_TILT_X_RAD)

TWO_PI = 2.0 * math.pi
FOUR_PI = 4.0 * math.pi
OMEGA_AMBER = FOUR_PI / 7.5
OMEGA_CYAN = FOUR_PI / 6.0

N_FINE = 34000
N_HERO = 2000
N_TOTAL = N_FINE + N_HERO

# Strictly monotonic PCHIP speed ramp slowing smoothly across the head-on wave collision (~3.4..5.8s).
PCHIP_ANCHORS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (2.2, 2.20),
    (3.4, 3.15),
    (5.8, 4.15),
    (9.5, 8.20),
    (12.8, 12.10),
    (15.0, 14.30),
)

LOOKDEV_SHOTS = ("hero", "macro", "floor", "aperture_glide", "rider", "twist_sweep")
INTERCEPT_SECONDARY_KEYS = ("macro", "rider", "twist_sweep", "floor")

# 6 beat-locked eye-level/macro Kino cuts synced to 26.0..41.0s score (drop at f=183 / 7.62s).
CINEMA_CUTS: tuple[tuple[int, int, str], ...] = (
    (0, 54, "macro"),
    (54, 106, "floor"),
    (106, 183, "aperture_glide"),
    (183, 254, "rider"),
    (254, 304, "twist_sweep"),
    (304, 360, "hero"),
)

DEFAULT_OUT_DIR = Path("out")


def resolve_adapter_exe(explicit: Path | None = None) -> Path | None:
    """Locate optional CybrVybe ``film-grass.exe`` without hardcoded repo paths."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_val = os.environ.get("CYBR_GRASS_ADAPTER")
    if env_val:
        candidates.append(Path(env_val))
    cg_file = Path(cybr_grass.__file__).resolve()
    if len(cg_file.parents) >= 3:
        candidates.append(cg_file.parents[2] / "integrations" / "cybrvybe" / "film-grass.exe")
    candidates.append(Path.cwd().parent / "cybr-grass" / "integrations" / "cybrvybe" / "film-grass.exe")

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def smooth01(x: float) -> float:
    c = max(0.0, min(1.0, x))
    return c * c * (3.0 - 2.0 * c)


def _tilt_points(pts: np.ndarray) -> np.ndarray:
    out = np.empty_like(pts, dtype=np.float64)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 1] * MOBIUS_CT - pts[..., 2] * MOBIUS_ST + MOBIUS_CENTER_Y_MM
    out[..., 2] = pts[..., 1] * MOBIUS_ST + pts[..., 2] * MOBIUS_CT
    return out


def _tilt_dirs(vecs: np.ndarray) -> np.ndarray:
    out = np.empty_like(vecs, dtype=np.float64)
    out[..., 0] = vecs[..., 0]
    out[..., 1] = vecs[..., 1] * MOBIUS_CT - vecs[..., 2] * MOBIUS_ST
    out[..., 2] = vecs[..., 1] * MOBIUS_ST + vecs[..., 2] * MOBIUS_CT
    return out


def _mobius_world_pt(u: float, normal_off_mm: float = 0.0) -> tuple[float, float, float]:
    cu, su = math.cos(u), math.sin(u)
    ch, sh = math.cos(0.5 * u), math.sin(0.5 * u)
    lx = MOBIUS_R_MM * cu + normal_off_mm * (-sh * cu)
    ly = normal_off_mm * ch
    lz = MOBIUS_R_MM * su + normal_off_mm * (-sh * su)
    wy = ly * MOBIUS_CT - lz * MOBIUS_ST + MOBIUS_CENTER_Y_MM
    wz = ly * MOBIUS_ST + lz * MOBIUS_CT
    return (ORIGIN_X + SCALE * lx, SCALE * wy, SCALE * wz)


def _mobius_world_dir(u: float, kind: str = "normal") -> tuple[float, float, float]:
    cu, su = math.cos(u), math.sin(u)
    ch, sh = math.cos(0.5 * u), math.sin(0.5 * u)
    if kind == "width":
        lx, ly, lz = ch * cu, sh, ch * su
    elif kind == "tangent":
        lx, ly, lz = -su, 0.0, cu
    else:
        lx, ly, lz = -sh * cu, ch, -sh * su
    dy = ly * MOBIUS_CT - lz * MOBIUS_ST
    dz = ly * MOBIUS_ST + lz * MOBIUS_CT
    inv = 1.0 / max(1.0e-8, math.sqrt(lx * lx + dy * dy + dz * dz))
    return (lx * inv, dy * inv, dz * inv)


# ==============================================================================
# Synthesized Floor PBR & Overhead-Only Obsidian Studio Lighting Dome
# ==============================================================================

def _lin_to_srgb_u8(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * (np.maximum(c, 1.0e-7) ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def _periodic_fbm(
    h: int,
    w: int,
    rng: np.random.Generator,
    freqs: tuple[float, ...],
    amps: tuple[float, ...],
    aniso_x: float = 1.0,
    aniso_y: float = 1.0,
) -> np.ndarray:
    fy = np.fft.fftfreq(h, d=1.0 / h)[:, None]
    fx = np.fft.rfftfreq(w, d=1.0 / w)[None, :]
    r2 = (fx * aniso_x) ** 2 + (fy * aniso_y) ** 2
    out = np.zeros((h, w), dtype=np.float32)
    for freq, amp in zip(freqs, amps):
        spec = (rng.standard_normal((h, fx.shape[1])) + 1j * rng.standard_normal((h, fx.shape[1]))).astype(np.complex64)
        band = np.exp(-0.5 * ((np.sqrt(r2) - freq) / max(1.0, freq * 0.45)) ** 2).astype(np.float32)
        layer = np.fft.irfft2(spec * band, s=(h, w)).astype(np.float32)
        std = float(np.std(layer))
        if std > 1.0e-6:
            layer /= std
        out += layer * float(amp)
    mn, mx = float(np.min(out)), float(np.max(out))
    return (out - mn) / max(1.0e-6, mx - mn)


def generate_floor_pbr(tex_dir: Path, force: bool = False, size: int = 1024) -> Path:
    tex_dir.mkdir(parents=True, exist_ok=True)
    names = ("cyber_floor_albedo.png", "cyber_floor_normal.png", "cyber_floor_orm.png")
    if not force and all((tex_dir / n).is_file() for n in names):
        print(f"[cache] Reusing PBR floor texture set in {tex_dir}", flush=True)
        return tex_dir

    t0 = time.perf_counter()
    rng = np.random.default_rng(4109)
    n_macro = _periodic_fbm(size, size, rng, (3.0, 7.0, 15.0), (1.0, 0.55, 0.28))
    n_mineral = _periodic_fbm(size, size, rng, (36.0, 82.0, 160.0), (0.65, 0.45, 0.25))
    brush = _periodic_fbm(size, size, rng, (48.0, 128.0), (0.7, 0.5), aniso_x=4.5, aniso_y=0.35)
    pore = _periodic_fbm(size, size, rng, (90.0, 190.0), (0.6, 0.4))

    base_lo = np.array([0.036, 0.041, 0.052], dtype=np.float32)
    base_hi = np.array([0.088, 0.096, 0.114], dtype=np.float32)
    alb = base_lo + (base_hi - base_lo) * (0.50 * n_macro + 0.30 * brush + 0.20 * n_mineral)[..., None]
    pit = np.clip((0.30 - pore) / 0.30, 0.0, 1.0)
    alb *= (1.0 - 0.30 * pit[..., None])

    height = np.clip(0.28 * n_macro + 0.42 * brush + 0.30 * n_mineral - 0.22 * pit, 0.0, 1.0)
    du = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dv = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx, ny, nz = -du * 3.4, -dv * 3.4, np.ones_like(height)
    inv_l = 1.0 / np.maximum(1.0e-6, np.sqrt(nx * nx + ny * ny + nz * nz))
    nrm = np.stack([nx * inv_l * 0.5 + 0.5, ny * inv_l * 0.5 + 0.5, nz * inv_l * 0.5 + 0.5], axis=-1)

    ao = np.clip(0.76 + 0.24 * height, 0.68, 1.0)
    rough = np.clip(0.14 + 0.13 * n_macro + 0.08 * (1.0 - brush) + 0.07 * pit, 0.12, 0.36)
    orm = np.stack([ao, rough, np.zeros_like(ao)], axis=-1)

    cv2.imwrite(str(tex_dir / names[0]), _lin_to_srgb_u8(alb)[:, :, ::-1])
    cv2.imwrite(str(tex_dir / names[1]), np.clip(np.rint(nrm * 255.0), 0, 255).astype(np.uint8)[:, :, ::-1])
    cv2.imwrite(str(tex_dir / names[2]), np.clip(np.rint(orm * 255.0), 0, 255).astype(np.uint8)[:, :, ::-1])
    print(f"    Synthesized floor PBR maps in {time.perf_counter() - t0:.2f}s -> {tex_dir}", flush=True)
    return tex_dir


def generate_mobius_hdri(path: Path, width: int = 2048, height: int = 1024) -> Path:
    """Obsidian studio lighting dome: dark horizon negative fill + strictly overhead k=4 strips."""
    path.parent.mkdir(parents=True, exist_ok=True)
    az = np.radians((np.arange(width, dtype=np.float32) + 0.5) * 360.0 / width - 180.0)[None, :]
    el = 90.0 - (np.arange(height, dtype=np.float32)[:, None] + 0.5) * 180.0 / height
    out = np.full((height, width, 3), np.array([0.004, 0.006, 0.010], dtype=np.float32), dtype=np.float32)

    def strip(az_deg: float, w_deg: float, el_deg: float, h_deg: float, rgb: list[float], k: float = 4.0) -> None:
        d = 2.0 * (1.0 - np.cos(az - np.radians(az_deg))) / (np.radians(w_deg) ** 2)
        out[:] += np.exp(-d - np.abs((el - el_deg) / h_deg) ** k)[:, :, None] * np.array(rgb, dtype=np.float32)

    # Zero bright low/eye-level (el < 32 deg) sky rectangles; crisp overhead softboxes carve titanium & glass.
    strip(-48, 12, 46, 8.0, [13.5, 9.8, 6.4], 4.0)    # warm molten studio key
    strip(36, 13, 42, 7.5, [5.0, 8.6, 13.8], 4.0)     # cool steel rim
    strip(138, 15, 50, 8.0, [9.5, 7.0, 4.5], 4.0)     # warm zenith accent
    strip(-142, 16, 48, 8.0, [4.6, 7.4, 11.6], 4.0)   # cool back rim
    strip(-18, 28, 66, 6.5, [13.0, 15.0, 18.5], 4.0)  # overhead hair strip
    strip(162, 34, 62, 7.0, [10.5, 11.8, 14.0], 4.0)  # overhead counter-strip
    strip(-86, 18, 74, 5.5, [11.0, 12.6, 15.2], 4.0)  # high zenith ribbon
    strip(92, 18, 72, 5.5, [9.5, 7.2, 4.8], 4.0)      # warm zenith counter-ribbon

    out = np.where(el[..., None] < -18.0, out * 0.20, out)
    if not cv2.imwrite(str(path), out[:, :, ::-1].astype(np.float32)):
        raise RuntimeError(f"Failed to write HDRI: {path}")
    return path


# ==============================================================================
# Stage Geometry: Floor, Obsidian Cyclorama Rotunda, Stator Plinth & Dual-Rail Mobius
# ==============================================================================

def _build_gallery_floor() -> dict[str, np.ndarray]:
    n_th = 160
    thetas = np.linspace(0.0, TWO_PI, n_th, endpoint=False, dtype=np.float64)
    ct, st = np.cos(thetas), np.sin(thetas)
    radii = (0.0, 140.0, 320.0, 560.0, 920.0, 1400.0, 2200.0)
    verts_l = [[0.0, 0.0, 0.0]]
    ring_starts = []
    for r_mm in radii[1:]:
        ring_starts.append(len(verts_l))
        for k in range(n_th):
            verts_l.append([r_mm * ct[k], 0.0, r_mm * st[k]])
    tris_l = []
    r0 = ring_starts[0]
    for k in range(n_th):
        kn = (k + 1) % n_th
        tris_l.extend([0, r0 + kn, r0 + k])
    for ri in range(len(ring_starts) - 1):
        a0, b0 = ring_starts[ri], ring_starts[ri + 1]
        for k in range(n_th):
            kn = (k + 1) % n_th
            tris_l.extend([a0 + k, a0 + kn, b0 + kn, a0 + k, b0 + kn, b0 + k])
    pos = np.asarray(verts_l, dtype=np.float32)
    return {
        "positions_mm": pos,
        "normals": np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), pos.shape).copy(),
        "tangents": np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float32), pos.shape).copy(),
        "colors": np.ones_like(pos),
        "indices": np.asarray(tris_l, dtype=np.uint32),
    }


def _merge_meshes(meshes: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    pos_l, nrm_l, tan_l, col_l, idx_l = [], [], [], [], []
    off = 0
    for m in meshes:
        pos_l.append(m["positions_mm"])
        nrm_l.append(m["normals"])
        tan_l.append(m["tangents"])
        col_l.append(m["colors"])
        idx_l.append(m["indices"] + np.uint32(off))
        off += len(m["positions_mm"])
    return {
        "positions_mm": np.concatenate(pos_l, axis=0),
        "normals": np.concatenate(nrm_l, axis=0),
        "tangents": np.concatenate(tan_l, axis=0),
        "colors": np.concatenate(col_l, axis=0),
        "indices": np.concatenate(idx_l, axis=0),
    }


def _build_overhead_softbox_arc(
    center_deg: float, span_deg: float, r_in: float, r_out: float, y_bot: float, y_top: float, n_seg: int = 16
) -> dict[str, np.ndarray]:
    """Slender downward-facing curved overhead ceiling softbox arc (mat 7)."""
    a0 = math.radians(center_deg - 0.5 * span_deg)
    a1 = math.radians(center_deg + 0.5 * span_deg)
    angs = np.linspace(a0, a1, n_seg + 1, dtype=np.float64)
    ca, sa = np.cos(angs), np.sin(angs)
    vl, nl, tl, il = [], [], [], []

    # Bottom glowing face (normal strictly downward: [0, -1, 0])
    base = len(vl)
    for k in range(n_seg + 1):
        vl.append([r_in * ca[k], y_bot, r_in * sa[k]])
        nl.append([0.0, -1.0, 0.0])
        tl.append([-sa[k], 0.0, ca[k]])
        vl.append([r_out * ca[k], y_bot, r_out * sa[k]])
        nl.append([0.0, -1.0, 0.0])
        tl.append([-sa[k], 0.0, ca[k]])
    for k in range(n_seg):
        i0, i1 = base + 2 * k, base + 2 * k + 1
        j0, j1 = base + 2 * (k + 1), base + 2 * (k + 1) + 1
        il.extend([i0, i1, j1, i0, j1, j0])

    # Thin inner/outer rims so strips read cleanly from oblique angles
    for r_rim, sgn in ((r_in, -1.0), (r_out, 1.0)):
        base = len(vl)
        for k in range(n_seg + 1):
            vl.append([r_rim * ca[k], y_bot, r_rim * sa[k]])
            nl.append([sgn * ca[k], 0.0, sgn * sa[k]])
            tl.append([-sa[k], 0.0, ca[k]])
            vl.append([r_rim * ca[k], y_top, r_rim * sa[k]])
            nl.append([sgn * ca[k], 0.0, sgn * sa[k]])
            tl.append([-sa[k], 0.0, ca[k]])
        for k in range(n_seg):
            i0, i1 = base + 2 * k, base + 2 * k + 1
            j0, j1 = base + 2 * (k + 1), base + 2 * (k + 1) + 1
            if sgn > 0:
                il.extend([i0, i1, j1, i0, j1, j0])
            else:
                il.extend([i0, j1, i1, i0, j0, j1])

    pos = np.asarray(vl, dtype=np.float32)
    return {
        "positions_mm": pos,
        "normals": unit(np.asarray(nl, dtype=np.float32)),
        "tangents": unit(np.asarray(tl, dtype=np.float32)),
        "colors": np.ones_like(pos),
        "indices": np.asarray(il, dtype=np.uint32),
    }


def _build_obsidian_rotunda() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Smooth 160-segment dark curved cyclorama rotunda (mat 6) + overhead softbox arcs (mat 7)."""
    n_th = 160
    thetas = np.linspace(0.0, TWO_PI, n_th, endpoint=False, dtype=np.float64)
    ct, st = np.cos(thetas), np.sin(thetas)
    profile = [
        (1480.0, -2.0),
        (1520.0, 45.0),
        (1555.0, 130.0),
        (1565.0, 1080.0),
        (1480.0, 1185.0),
        (1280.0, 1245.0),
        (920.0, 1260.0),
        (920.0, 1320.0),
    ]
    rv, rn, rt, ri_l = [], [], [], []
    seg_normal_checks = []
    for si in range(len(profile) - 1):
        r_a, y_a = profile[si]
        r_b, y_b = profile[si + 1]
        dr, dy = r_b - r_a, y_b - y_a
        ln = max(1.0e-8, math.hypot(dr, dy))
        # Inward & downward normal matching winding [a0, b0, b1], [a0, b1, a1]
        nr, ny = -dy / ln, dr / ln
        seg_normal_checks.append((si, nr, ny))
        base_i = len(rv)
        for k in range(n_th):
            c, s = ct[k], st[k]
            rv.append([r_a * c, y_a, r_a * s])
            rn.append([nr * c, ny, nr * s])
            rt.append([-s, 0.0, c])
            rv.append([r_b * c, y_b, r_b * s])
            rn.append([nr * c, ny, nr * s])
            rt.append([-s, 0.0, c])
        for k in range(n_th):
            kn = (k + 1) % n_th
            a0, a1 = base_i + 2 * k, base_i + 2 * k + 1
            b0, b1 = base_i + 2 * kn, base_i + 2 * kn + 1
            ri_l.extend([a0, b0, b1, a0, b1, a1])

    # Explicit inward wall & downward ceiling normal verification
    wall_nr, _wall_ny = seg_normal_checks[2][1], seg_normal_checks[2][2]
    if (-wall_nr) <= 0.5:
        raise RuntimeError(f"Rotunda wall normal does not point inward: nr={wall_nr:.3f}")
    for ceil_idx in (4, 5):
        _cnr, cny = seg_normal_checks[ceil_idx][1], seg_normal_checks[ceil_idx][2]
        if cny >= -0.2:
            raise RuntimeError(f"Rotunda ceiling normal seg {ceil_idx} does not point downward: ny={cny:.3f}")

    pos = np.asarray(rv, dtype=np.float32)
    rotunda = {
        "positions_mm": pos,
        "normals": unit(np.asarray(rn, dtype=np.float32)),
        "tangents": unit(np.asarray(rt, dtype=np.float32)),
        "colors": np.ones_like(pos),
        "indices": np.asarray(ri_l, dtype=np.uint32),
    }

    softboxes = [
        _build_overhead_softbox_arc(ang_deg, span_deg=46.0, r_in=840.0, r_out=900.0, y_bot=1235.0, y_top=1250.0)
        for ang_deg in (35.0, 125.0, 215.0, 305.0)
    ]
    print(f"    Built obsidian rotunda cyclorama (verts={len(pos)}, wall_dot_in={-wall_nr:.3f}) + 4 overhead softbox arcs", flush=True)
    return rotunda, _merge_meshes(softboxes)


def _build_mobius_core(n_u: int = 320) -> dict[str, np.ndarray]:
    """Watertight 2-manifold CNC dual-rail anodized-titanium Mobius core w/ inlaid copper edge rails."""
    w = MOBIUS_W_MM
    h_bed = MOBIUS_BED_H_MM
    h_rail = MOBIUS_RAIL_H_MM
    w_in = MOBIUS_RAIL_IN_MM
    c = MOBIUS_CHAMFER_MM

    half_loop = [
        (w, h_rail - c),        # 0: outer right bevel (copper)
        (w - c, h_rail),        # 1: outer right crown (copper)
        (w_in + 1.0, h_rail),   # 2: inner right crown
        (w_in, h_bed),          # 3: step down to flat bed
        (0.0, h_bed),           # 4: bed center
        (-w_in, h_bed),         # 5: step up to left rail
        (-w_in - 1.0, h_rail),  # 6: inner left crown
        (-w + c, h_rail),       # 7: outer left crown (copper)
        (-w, h_rail - c),       # 8: outer left bevel (copper)
        (-w, 0.0),              # 9: outer web center
    ]
    profile = np.asarray(half_loop + [(-a, -b) for a, b in half_loop], dtype=np.float64)
    m = len(profile)
    half_m = m // 2
    copper_k = {0, 1, 7, 8, 10, 11, 17, 18}
    assert np.max(np.abs(profile[half_m:] + profile[:half_m])) < 1.0e-12

    us = np.linspace(0.0, TWO_PI, n_u, endpoint=False, dtype=np.float64)
    cu, su = np.cos(us), np.sin(us)
    ch, sh = np.cos(0.5 * us), np.sin(0.5 * us)

    c_pos = np.stack([MOBIUS_R_MM * cu, np.zeros_like(cu), MOBIUS_R_MM * su], axis=1)
    w_vec = np.stack([ch * cu, sh, ch * su], axis=1)
    n_vec = np.stack([-sh * cu, ch, -sh * su], axis=1)
    t_vec = np.stack([-su, np.zeros_like(su), cu], axis=1)

    a = profile[None, :, 0]
    b = profile[None, :, 1]
    pts = _tilt_points(c_pos[:, None, :] + a[:, :, None] * w_vec[:, None, :] + b[:, :, None] * n_vec[:, None, :]).reshape(-1, 3)
    tans = np.broadcast_to(_tilt_dirs(t_vec)[:, None, :], (n_u, m, 3)).reshape(-1, 3)

    prof_cols = np.ones((m, 3), dtype=np.float32)
    for k in copper_k:
        prof_cols[k] = (1.0, 0.0, 0.0)
    cols = np.tile(prof_cols, (n_u, 1))

    tris = []
    for i in range(n_u):
        is_seam = (i == n_u - 1)
        i_next = 0 if is_seam else (i + 1)
        for k in range(m):
            kn = (k + 1) % m
            k_next = (k + half_m) % m if is_seam else k
            kn_next = (kn + half_m) % m if is_seam else kn
            v0 = i * m + k
            v1 = i_next * m + k_next
            v2 = i_next * m + kn_next
            v3 = i * m + kn
            tris.extend([v0, v3, v2, v0, v2, v1])

    idx = np.asarray(tris, dtype=np.uint32).reshape(-1, 3)
    edge_counts: Counter[tuple[int, int]] = Counter()
    for t0, t1, t2 in idx.tolist():
        for ea, eb in ((t0, t1), (t1, t2), (t2, t0)):
            edge_counts[(ea, eb) if ea < eb else (eb, ea)] += 1
    non_manifold = sum(1 for cnt in edge_counts.values() if cnt != 2)
    if non_manifold != 0:
        raise RuntimeError(f"Dual-rail Mobius core is NOT watertight 2-manifold: {non_manifold} bad edges!")

    fn = np.cross(pts[idx[:, 1]] - pts[idx[:, 0]], pts[idx[:, 2]] - pts[idx[:, 0]])
    nrms = np.zeros_like(pts, dtype=np.float64)
    np.add.at(nrms, idx[:, 0], fn)
    np.add.at(nrms, idx[:, 1], fn)
    np.add.at(nrms, idx[:, 2], fn)
    nrms = unit(nrms)

    ref_n = _tilt_dirs(np.array([0.0, 1.0, 0.0], dtype=np.float64))
    if float(np.dot(nrms[4], ref_n)) < 0.90:
        raise RuntimeError(f"Dual-rail Mobius core normal inverted at bed center: dot={np.dot(nrms[4], ref_n):.3f}")

    print(f"    Built watertight CNC dual-rail Mobius core: verts={len(pts)}, tris={len(idx)}, bad_edges=0", flush=True)
    return {
        "positions_mm": pts.astype(np.float32),
        "normals": nrms.astype(np.float32),
        "tangents": unit(tans.astype(np.float32)),
        "colors": cols,
        "indices": idx.reshape(-1),
    }


def _build_stator_plinth() -> dict[str, np.ndarray]:
    """Multi-tiered CNC-turned anodized-titanium electromagnetic stator plinth w/ inlaid copper ring."""
    n_th = 160
    thetas = np.linspace(0.0, TWO_PI, n_th, endpoint=False, dtype=np.float64)
    ct, st = np.cos(thetas), np.sin(thetas)
    profile = [
        (210.0, -0.5, False),
        (210.0, 4.0, False),
        (216.0, 8.0, False),
        (232.0, 8.0, False),
        (236.0, 15.5, True),
        (246.0, 15.5, True),
        (250.0, 11.0, False),
        (274.0, 11.0, False),
        (280.0, 16.0, False),
        (294.0, 16.0, False),
        (308.0, 6.5, False),
        (326.0, 2.5, False),
        (328.0, -0.5, False),
        (210.0, -0.5, False),
    ]
    rv, rn, rt, rc, ri_l = [], [], [], [], []
    for si in range(len(profile) - 1):
        r_a, y_a, cu_a = profile[si]
        r_b, y_b, cu_b = profile[si + 1]
        dr, dy = r_b - r_a, y_b - y_a
        ln = max(1.0e-8, math.hypot(dr, dy))
        nr, ny = -dy / ln, dr / ln
        col_a = (1.0, 0.0, 0.0) if cu_a else (1.0, 1.0, 1.0)
        col_b = (1.0, 0.0, 0.0) if cu_b else (1.0, 1.0, 1.0)
        base_i = len(rv)
        for k in range(n_th):
            c, s = ct[k], st[k]
            rv.append([r_a * c, y_a, r_a * s])
            rn.append([nr * c, ny, nr * s])
            rt.append([-s, 0.0, c])
            rc.append(col_a)
            rv.append([r_b * c, y_b, r_b * s])
            rn.append([nr * c, ny, nr * s])
            rt.append([-s, 0.0, c])
            rc.append(col_b)
        for k in range(n_th):
            kn = (k + 1) % n_th
            a0, a1 = base_i + 2 * k, base_i + 2 * k + 1
            b0, b1 = base_i + 2 * kn, base_i + 2 * kn + 1
            ri_l.extend([a0, b0, b1, a0, b1, a1])
    return {
        "positions_mm": np.asarray(rv, dtype=np.float32),
        "normals": unit(np.asarray(rn, dtype=np.float32)),
        "tangents": unit(np.asarray(rt, dtype=np.float32)),
        "colors": np.asarray(rc, dtype=np.float32),
        "indices": np.asarray(ri_l, dtype=np.uint32),
    }


# ==============================================================================
# 36,000 Hair-Fine Cleaved Optical Glass Filaments + 72 Hz Elastic ODE Solver
# ==============================================================================

def _write_mobius_fibers_chunk(
    f,
    material: int,
    rest_paths: np.ndarray,
    organs: np.ndarray,
    scale: float,
    origin_arr: np.ndarray,
) -> None:
    page_specs = {1: (9, 8), 2: (12, 12)}
    for pages, (rows, cols) in page_specs.items():
        sel = organs[organs[:, 3] == pages]
        if not len(sel):
            continue
        tri = ring_indices(rows, cols, verify=True)
        n_v = pages * 72
        idx = (tri[None, :] + np.arange(len(sel), dtype=np.uint32)[:, None] * n_v).reshape(-1)
        ids = (sel[:, 0].astype(np.int32) // 12)
        p_sel = rest_paths[ids]
        t_rows = np.linspace(0.0, 11.0, rows, dtype=np.float32)
        k0 = np.clip(np.floor(t_rows).astype(np.int32), 0, 10)
        frac = (t_rows - k0)[None, :, None, None]
        spine = p_sel[:, k0, None, :] * (1.0 - frac) + p_sel[:, k0 + 1, None, :] * frac
        axis0 = unit(p_sel[:, 1] - p_sel[:, 0]).astype(np.float32)
        az = sel[:, 8].astype(np.float32)
        rt = np.clip(sel[:, 10].astype(np.float32), -0.999, 0.999)
        rh = np.sqrt(np.maximum(0.0, 1.0 - rt * rt)).astype(np.float32)
        ref_v = np.stack([rh * np.cos(az), rt, rh * np.sin(az)], axis=1)
        side0 = unit(np.cross(ref_v, axis0)).astype(np.float32)
        face0 = unit(np.cross(side0, axis0)).astype(np.float32)
        angles = (np.arange(cols, dtype=np.float32) * (TWO_PI / cols))[None, None, :, None]
        rad_dir = np.cos(angles) * side0[:, None, None, :] + np.sin(angles) * face0[:, None, None, :]
        w_col = sel[:, 1, None, None, None].astype(np.float32)
        taper = (1.0 - 0.08 * np.linspace(0.0, 1.0, rows, dtype=np.float32))[None, :, None, None].copy()
        taper[:, -1, :, :] = 0.03
        pts = (spine + rad_dir * (w_col * taper)).reshape(len(sel), n_v, 3)

        v = np.zeros((len(sel), n_v, 16), dtype=np.float32)
        v[:, :, :3] = pts * np.float32(scale) + origin_arr
        v[:, :, 5] = 1.0
        v[:, :, 8] = 1.0
        v[:, :, 11:] = 1.0
        f.write(_CHUNK_HEADER.pack(int(material), v.size // 16, idx.size))
        v.astype("<f4").tofile(f)
        idx.astype("<u4").tofile(f)
        fields = np.repeat(sel, pages, axis=0)
        fields[:, 3] = 100 * pages + np.tile(np.arange(pages), len(sel))
        fields.astype("<f4").tofile(f)


def _generate_mobius_uv_blue_noise(n_target: int, v_lim: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    mean_circ = FOUR_PI * MOBIUS_R_MM
    height_v = 2.0 * v_lim
    area = mean_circ * height_v
    spacing_mm = math.sqrt((area / (n_target * 1.65)) / 0.8660254)
    n_rows = max(6, int(round(height_v / (spacing_mm * 0.8660254))))
    dv_exact = height_v / n_rows
    n_cols = max(32, int(round(FOUR_PI / (spacing_mm / MOBIUS_R_MM))))
    du_exact = FOUR_PI / n_cols

    u_list, v_list = [], []
    for ri in range(n_rows):
        v_base = -v_lim + (ri + 0.5) * dv_exact
        u_off = 0.5 * du_exact if (ri & 1) else 0.0
        us = np.arange(n_cols, dtype=np.float64) * du_exact + u_off
        vs = np.full_like(us, v_base)
        us = (us + rng.uniform(-0.28 * du_exact, 0.28 * du_exact, us.shape)) % FOUR_PI
        vs = np.clip(vs + rng.uniform(-0.28 * dv_exact, 0.28 * dv_exact, vs.shape), -v_lim, v_lim)
        u_list.append(us)
        v_list.append(vs)

    u_all = np.concatenate(u_list)
    v_all = np.concatenate(v_list)
    j = np.sqrt((MOBIUS_R_MM + v_all * np.cos(0.5 * u_all)) ** 2 + 0.25 * v_all * v_all)
    j_max = math.hypot(MOBIUS_R_MM + v_lim, 0.5 * v_lim)
    keep = rng.random(len(u_all)) < (j / j_max)
    u_acc, v_acc = u_all[keep], v_all[keep]
    if len(u_acc) < n_target:
        raise RuntimeError(f"Mobius UV sampler accepted only {len(u_acc)} < {n_target} roots!")
    perm = rng.permutation(len(u_acc))[:n_target]
    return u_acc[perm], v_acc[perm]


def _build_mobius_fibers(seed: int = 6209) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    v_lim = MOBIUS_W_MM - MOBIUS_PAD_MM
    u, v = _generate_mobius_uv_blue_noise(N_TOTAL, v_lim, rng)

    cu, su = np.cos(u), np.sin(u)
    ch, sh = np.cos(0.5 * u), np.sin(0.5 * u)
    c_pos = np.stack([MOBIUS_R_MM * cu, np.zeros_like(cu), MOBIUS_R_MM * su], axis=1)
    w_loc = np.stack([ch * cu, sh, ch * su], axis=1)
    n0_loc = np.stack([-sh * cu, ch, -sh * su], axis=1)
    tc_loc = np.stack([-su, np.zeros_like(su), cu], axis=1)

    t_loc = unit((MOBIUS_R_MM + v * ch)[:, None] * tc_loc + (0.5 * v)[:, None] * n0_loc)
    roots = _tilt_points(c_pos + v[:, None] * w_loc + MOBIUS_BED_H_MM * n0_loc)
    n_face = unit(_tilt_dirs(n0_loc))
    t_dir = unit(_tilt_dirs(t_loc))
    w_dir = unit(_tilt_dirs(w_loc))

    is_hero = np.zeros(N_TOTAL, dtype=bool)
    is_hero[N_FINE:] = True

    vn = v / v_lim
    edge_taper = 0.78 + 0.22 * (1.0 - vn * vn)
    wave_h = 0.08 * np.cos(u * 1.5) + 0.05 * np.sin(u * 3.0)
    h_fine = rng.uniform(44.0, 74.0, N_TOTAL) * (edge_taper + wave_h)
    h_hero = rng.uniform(66.0, 92.0, N_TOTAL) * (edge_taper + 0.6 * wave_h)
    heights = np.where(is_hero, h_hero, h_fine)

    w_mm = np.where(is_hero, rng.uniform(0.44, 0.60, N_TOTAL), rng.uniform(0.22, 0.34, N_TOTAL))
    pages = np.where(is_hero, 2.0, 1.0)
    age = np.where(is_hero, 0.85, 0.20)
    seeds = rng.random(N_TOTAL)

    az = np.arctan2(w_dir[:, 2], w_dir[:, 0]).astype(np.float32)
    twist = np.clip(w_dir[:, 1], -0.999, 0.999).astype(np.float32)

    s_seg = np.arange(1, 12, dtype=np.float64) / 11.0
    curve = s_seg[None, :] ** 1.35
    fan_w = (0.11 * vn + rng.normal(0.0, 0.032, N_TOTAL))[:, None] * curve
    fan_t = rng.normal(0.0, 0.030, (N_TOTAL, 11)) * curve
    dirs = n_face[:, None, :] + fan_w[:, :, None] * w_dir[:, None, :] + fan_t[:, :, None] * t_dir[:, None, :]
    dirs /= np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))

    seg_lens = np.broadcast_to((heights / 11.0)[:, None], (N_TOTAL, 11)).copy()
    rest_paths = np.empty((N_TOTAL, 12, 3), dtype=np.float64)
    rest_paths[:, 0, :] = roots
    rest_paths[:, 1:, :] = roots[:, None, :] + np.cumsum(dirs * seg_lens[:, :, None], axis=1)

    omega0 = np.clip(14.5 * (w_mm / 0.30) * ((62.0 / heights) ** 1.6), 6.5, 22.0)
    zeta = rng.uniform(0.16, 0.28, N_TOTAL)

    offsets = np.arange(N_TOTAL, dtype=np.float32) * 12.0
    organs = np.zeros((N_TOTAL, 12), dtype=np.float32)
    organs[:, 0] = offsets
    organs[:, 1] = w_mm.astype(np.float32)
    organs[:, 2] = 9.0
    organs[:, 3] = pages.astype(np.float32)
    organs[:, 4:7] = 1.0
    organs[:, 7] = age.astype(np.float32)
    organs[:, 8] = az
    organs[:, 9] = -1001.0
    organs[:, 10] = twist
    organs[:, 11] = seeds.astype(np.float32)

    print(
        f"    Generated {N_FINE} hair-fine (pages=1) + {N_HERO} hero (pages=2) optical fibers "
        f"(total={N_TOTAL}, bed v in [-{v_lim:.1f}, +{v_lim:.1f}]mm)",
        flush=True,
    )
    return {
        "u": u,
        "v": v,
        "roots": roots,
        "n_face": n_face,
        "t_dir": t_dir,
        "w_dir": w_dir,
        "base_dirs": dirs,
        "seg_lens": seg_lens,
        "omega0": omega0,
        "zeta": zeta,
        "rest_paths": rest_paths.astype(np.float32),
        "organs_fine": organs[:N_FINE],
        "organs_hero": organs[N_FINE:],
        "phase": seeds * TWO_PI,
    }


def _ang_diff_4pi(u: np.ndarray, center: float) -> np.ndarray:
    return ((u - center + TWO_PI) % FOUR_PI) - TWO_PI


def _wave_forcing(fib: dict, t_sec: float) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    u, v, ph = fib["u"], fib["v"], fib["phase"]
    u_a1 = (t_sec * OMEGA_AMBER) % FOUR_PI
    u_a2 = (u_a1 + TWO_PI) % FOUR_PI
    da1 = _ang_diff_4pi(u, u_a1)
    da2 = _ang_diff_4pi(u, u_a2)
    env_a = np.exp(-((da1 / 0.60) ** 2)) + np.exp(-((da2 / 0.60) ** 2))

    u_c1 = (-t_sec * OMEGA_CYAN + 1.05 * math.pi) % FOUR_PI
    u_c2 = (u_c1 + TWO_PI) % FOUR_PI
    dc1 = _ang_diff_4pi(u, u_c1)
    dc2 = _ang_diff_4pi(u, u_c2)
    env_c = np.maximum(np.exp(-((dc1 / 0.54) ** 2)), np.exp(-((dc2 / 0.54) ** 2)))

    f_t = 0.56 * env_a - 0.30 * env_c + 0.065 * np.sin(1.4 * t_sec + u * 2.0 + ph)
    f_w = 0.44 * env_c * np.sin(v * 0.048 + u * 1.5 - t_sec * 3.2) + 0.05 * np.cos(1.1 * t_sec + u * 3.0 + v * 0.04 + ph)
    return f_t, f_w, u_a1, u_a2, u_c1, u_c2


def _eval_ode_frame(
    fib: dict,
    q_t: np.ndarray,
    q_w: np.ndarray,
    t_sec: float,
    u_nodes: np.ndarray,
    s_profile: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float]:
    u = fib["u"]
    u_a1 = (t_sec * OMEGA_AMBER) % FOUR_PI
    u_a2 = (u_a1 + TWO_PI) % FOUR_PI
    da1 = _ang_diff_4pi(u, u_a1)
    da2 = _ang_diff_4pi(u, u_a2)
    env_a1 = np.exp(-((da1 / 0.60) ** 2))
    env_a2 = np.exp(-((da2 / 0.60) ** 2))
    prog_a1 = (0.66 - da1) / 1.32
    prog_a2 = (0.66 - da2) / 1.32
    pa1 = env_a1[:, None] * (0.40 + 1.15 * np.exp(-(((u_nodes[None, :] - prog_a1[:, None]) / 0.25) ** 2)))
    pa2 = env_a2[:, None] * (0.40 + 1.15 * np.exp(-(((u_nodes[None, :] - prog_a2[:, None]) / 0.25) ** 2)))
    pulse_amber = np.maximum(pa1, pa2)

    u_c1 = (-t_sec * OMEGA_CYAN + 1.05 * math.pi) % FOUR_PI
    u_c2 = (u_c1 + TWO_PI) % FOUR_PI
    env_c = np.maximum(np.exp(-((_ang_diff_4pi(u, u_c1) / 0.54) ** 2)), np.exp(-((_ang_diff_4pi(u, u_c2) / 0.54) ** 2)))
    u_climb = 0.5 + 0.5 * np.cos(u_nodes[None, :] * 4.4 - t_sec * 5.2 + u[:, None] * 2.0)
    pulse_cyan = env_c[:, None] * (0.40 + 1.12 * u_climb)
    pulse_signed = np.clip(pulse_amber - pulse_cyan, -1.75, 1.75)

    dirs = (
        fib["base_dirs"]
        + (q_t[:, None] * s_profile[None, :])[:, :, None] * fib["t_dir"][:, None, :]
        + (q_w[:, None] * s_profile[None, :])[:, :, None] * fib["w_dir"][:, None, :]
    )
    d_unit = dirs / np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))
    n_face = fib["n_face"]
    dot_n = np.sum(d_unit * n_face[:, None, :], axis=2)
    min_dot = 0.54
    need_lift = dot_n < min_dot
    if np.any(need_lift):
        tang_part = d_unit - dot_n[:, :, None] * n_face[:, None, :]
        t_norm = np.maximum(1.0e-12, np.linalg.norm(tang_part, axis=2, keepdims=True))
        lifted = min_dot * n_face[:, None, :] + math.sqrt(1.0 - min_dot * min_dot) * (tang_part / t_norm)
        d_unit = np.where(need_lift[:, :, None], lifted, d_unit)
        d_unit /= np.maximum(1.0e-12, np.linalg.norm(d_unit, axis=2, keepdims=True))

    roots = fib["roots"]
    seg_lens = fib["seg_lens"]
    pos = np.empty((N_TOTAL, 12, 3), dtype=np.float64)
    pos[:, 0, :] = roots
    pos[:, 1:, :] = roots[:, None, :] + np.cumsum(d_unit * seg_lens[:, :, None], axis=1)

    dl = np.linalg.norm(np.diff(pos, axis=1), axis=2)
    max_arc_err = float(np.max(np.abs(dl - seg_lens) / seg_lens))
    core_h = np.sum((pos[:, 1:, :] - roots[:, None, :]) * n_face[:, None, :], axis=2)
    max_core_pen = float(max(0.0, np.max(-core_h)))
    min_y_mm = float(np.min(pos[:, :, 1]))
    max_floor_pen = float(max(0.0, -min_y_mm))

    xyzt = np.empty((N_TOTAL, 12, 4), dtype=np.float32)
    xyzt[:, :, :3] = pos.astype(np.float32)
    xyzt[:, :, 3] = pulse_signed.astype(np.float32)
    return xyzt, max_arc_err, max_core_pen, max_floor_pen, min_y_mm


def _detect_collision_times(sim_t_curve: np.ndarray, fps: float) -> list[float]:
    hits: list[float] = []
    prev_min: float | None = None
    for i, ts in enumerate(sim_t_curve):
        ua1 = (ts * OMEGA_AMBER) % FOUR_PI
        uc1 = (-ts * OMEGA_CYAN + 1.05 * math.pi) % FOUR_PI
        uc2 = (uc1 + TWO_PI) % FOUR_PI
        d_a = min(abs(((ua1 - uc1 + TWO_PI) % FOUR_PI) - TWO_PI), abs(((ua1 - uc2 + TWO_PI) % FOUR_PI) - TWO_PI))
        if prev_min is not None and prev_min >= 0.0 and d_a < 0.14:
            if not hits or (i / fps - hits[-1]) > 0.85:
                hits.append(round(i / float(fps), 4))
        prev_min = d_a
    return hits


def export_mobius_preview_ply(
    out_path: str | Path,
    n_u: int = 320,
    max_fibers: int = 6000,
    seed: int = 6209,
) -> Path:
    """Standalone preview exporter writing dual-rail Mobius core + plinth + sampled fibers as ``.ply``."""
    core_mesh = _build_mobius_core(n_u=n_u)
    plinth_mesh = _build_stator_plinth()
    core_col = np.where(core_mesh["colors"][:, 1:2] < 0.5, [0.78, 0.48, 0.24], [0.16, 0.18, 0.21]).astype(np.float32)
    plinth_col = np.where(plinth_mesh["colors"][:, 1:2] < 0.5, [0.78, 0.48, 0.24], [0.12, 0.14, 0.17]).astype(np.float32)

    parts_pos = [core_mesh["positions_mm"], plinth_mesh["positions_mm"]]
    parts_nrm = [core_mesh["normals"], plinth_mesh["normals"]]
    parts_col = [core_col, plinth_col]
    parts_idx = [core_mesh["indices"], plinth_mesh["indices"] + np.uint32(len(core_mesh["positions_mm"]))]
    v_off = len(core_mesh["positions_mm"]) + len(plinth_mesh["positions_mm"])

    if max_fibers > 0:
        fib = _build_mobius_fibers(seed=seed)
        n_sel = min(max_fibers, N_TOTAL)
        step = max(1, N_TOTAL // n_sel)
        sel_ids = np.arange(0, N_TOTAL, step, dtype=np.int32)[:n_sel]
        paths = fib["rest_paths"][sel_ids][:, (0, 5, 11), :]  # 3 stations -> 2 segments
        t_dir = fib["t_dir"][sel_ids]
        w_dir = fib["w_dir"][sel_ids]
        u_sel = fib["u"][sel_ids]
        r_base = np.where(sel_ids >= N_FINE, 1.35, 0.85).astype(np.float32)[:, None]

        # Build compact 3-sided tapered glass prisms along each sampled fiber centerline.
        ang = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], dtype=np.float32)
        radial = np.cos(ang)[None, :, None] * t_dir[:, None, :] + np.sin(ang)[None, :, None] * w_dir[:, None, :]
        ring0 = paths[:, 0:1, :] + radial * r_base[:, :, None]
        ring1 = paths[:, 1:2, :] + radial * (r_base[:, :, None] * 0.85)
        ring2 = paths[:, 2:3, :] + radial * (r_base[:, :, None] * 0.35)
        f_pos = np.concatenate([ring0, ring1, ring2], axis=1).reshape(-1, 3).astype(np.float32)
        f_nrm = np.tile(radial, (1, 3, 1)).reshape(-1, 3).astype(np.float32)

        amber_w = (0.5 + 0.5 * np.cos(u_sel * 0.5)).astype(np.float32)[:, None]
        tip_col = amber_w * np.array([0.96, 0.62, 0.22], dtype=np.float32) + (1.0 - amber_w) * np.array([0.20, 0.78, 0.98], dtype=np.float32)
        root_col = np.full((n_sel, 3), 0.08, dtype=np.float32)
        mid_col = 0.55 * root_col + 0.45 * tip_col
        f_col = np.concatenate(
            [np.repeat(root_col[:, None, :], 3, axis=1), np.repeat(mid_col[:, None, :], 3, axis=1), np.repeat(tip_col[:, None, :], 3, axis=1)],
            axis=1,
        ).reshape(-1, 3).astype(np.float32)

        base_tri = np.array(
            [
                0, 1, 4, 0, 4, 3,
                1, 2, 5, 1, 5, 4,
                2, 0, 3, 2, 3, 5,
                3, 4, 7, 3, 7, 6,
                4, 5, 8, 4, 8, 7,
                5, 3, 6, 5, 6, 8,
            ],
            dtype=np.uint32,
        )
        f_idx = (base_tri[None, :] + np.arange(n_sel, dtype=np.uint32)[:, None] * 9 + np.uint32(v_off)).reshape(-1)
        parts_pos.append(f_pos)
        parts_nrm.append(f_nrm)
        parts_col.append(f_col)
        parts_idx.append(f_idx)

    pos_all = np.concatenate(parts_pos, axis=0)
    nrm_all = np.concatenate(parts_nrm, axis=0)
    col_all = np.concatenate(parts_col, axis=0)
    idx_all = np.concatenate(parts_idx, axis=0)
    return export_ply(out_path, pos_all, colors=col_all, normals=nrm_all, indices=idx_all, scale=SCALE, colors_linear=True)


def bake_mobius_assets(
    force: bool = False,
    lookdev: bool = False,
    rebuild_ode: bool = False,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path, Path, Path, Path, dict]:
    cache_dir = out_dir / "cache"
    tex_dir_path = cache_dir / "textures"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / "mobius_field.bin"
    nodes_path = cache_dir / ("mobius_field_lookdev.nodes" if lookdev else "mobius_field.nodes")
    hdri_path = cache_dir / "mobius_studio_2k.hdr"
    meta_path = cache_dir / ("mobius_meta_lookdev.json" if lookdev else "mobius_meta.json")
    tel_path = cache_dir / "mobius_telemetry.npz"
    tex_dir = generate_floor_pbr(tex_dir_path, force=force)

    n_out = 1 if lookdev else TOTAL_FRAMES
    expected_nodes_bytes = n_out * _CYBRVYBE_TOTAL_SLOTS * 16
    existing_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    stage_current = (
        not force
        and existing_meta.get("stage_version") == STAGE_VERSION
        and bin_path.is_file()
        and hdri_path.is_file()
    )
    ode_valid = (
        not rebuild_ode
        and nodes_path.is_file()
        and nodes_path.stat().st_size == expected_nodes_bytes
        and (lookdev or tel_path.is_file())
    )

    if stage_current and ode_valid:
        print(f"[cache] Reusing V3 Mobius stage & ODE cache in {cache_dir}", flush=True)
        return bin_path, nodes_path, hdri_path, tex_dir, tel_path, existing_meta

    t0 = time.perf_counter()
    print("[1/3] Generating V3 overhead-only obsidian studio HDRI (2048x1024)...", flush=True)
    generate_mobius_hdri(hdri_path, width=2048, height=1024)

    print("[2/3] Building floor, obsidian rotunda cyclorama, stator plinth, dual-rail core & 36,000 glass fibers...", flush=True)
    floor_mesh = _build_gallery_floor()
    core_mesh = _build_mobius_core(n_u=320)
    plinth_mesh = _build_stator_plinth()
    metal_mesh = _merge_meshes([core_mesh, plinth_mesh])
    rotunda_mesh, softbox_mesh = _build_obsidian_rotunda()
    fib = _build_mobius_fibers(seed=6209)
    if N_TOTAL * 12 > CYBRVYBE_META_BASE:
        raise RuntimeError(f"Total vertices {N_TOTAL * 12} exceed CYBRVYBE_META_BASE ({CYBRVYBE_META_BASE})!")

    with bin_path.open("wb") as f:
        _write_chunk(f, 2, floor_mesh["positions_mm"], floor_mesh["normals"], floor_mesh["tangents"], floor_mesh["colors"], floor_mesh["indices"], SCALE, ORIGIN)
        _write_chunk(f, 5, metal_mesh["positions_mm"], metal_mesh["normals"], metal_mesh["tangents"], metal_mesh["colors"], metal_mesh["indices"], SCALE, ORIGIN)
        _write_chunk(f, 6, rotunda_mesh["positions_mm"], rotunda_mesh["normals"], rotunda_mesh["tangents"], rotunda_mesh["colors"], rotunda_mesh["indices"], SCALE, ORIGIN)
        _write_chunk(f, 7, softbox_mesh["positions_mm"], softbox_mesh["normals"], softbox_mesh["tangents"], softbox_mesh["colors"], softbox_mesh["indices"], SCALE, ORIGIN)
        _write_mobius_fibers_chunk(f, 3, fib["rest_paths"], fib["organs_fine"], SCALE, ORIGIN)
        _write_mobius_fibers_chunk(f, 4, fib["rest_paths"], fib["organs_hero"], SCALE, ORIGIN)

    print(
        f"    Wrote {bin_path.name} ({bin_path.stat().st_size / (1024 * 1024):.1f} MiB, stage_v={STAGE_VERSION}) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    if ode_valid:
        print(f"[3/3] Reusing verified ODE cache {nodes_path.name} ({nodes_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
        meta = dict(existing_meta)
        if not meta and not lookdev and tel_path.is_file():
            tel_npz = np.load(tel_path)
            meta = {
                "total_frames": n_out,
                "fps": FPS,
                "total_fibers": N_TOTAL,
                "fine_fibers": N_FINE,
                "hero_relays": N_HERO,
                "collision_times": tel_npz["collision_times"].tolist(),
            }
        meta["stage_version"] = STAGE_VERSION
        meta["version"] = STAGE_VERSION
        meta["total_frames"] = n_out
        meta["fps"] = FPS
        meta["total_fibers"] = N_TOTAL
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return bin_path, nodes_path, hdri_path, tex_dir, tel_path, meta

    sim_t_curve = np.array([2.25], dtype=np.float64) if lookdev else pchip_speed_ramp(TOTAL_FRAMES, FPS, PCHIP_ANCHORS)
    print(f"[3/3] Baking {n_out} 72 Hz 2nd-order elastic cantilever ODE frame(s) (1.5s warm-up)...", flush=True)
    t1 = time.perf_counter()

    omega2 = fib["omega0"] ** 2
    damp2 = 2.0 * fib["zeta"] * fib["omega0"]
    q_t = np.zeros(N_TOTAL, dtype=np.float64)
    q_w = np.zeros(N_TOTAL, dtype=np.float64)
    v_t = np.zeros(N_TOTAL, dtype=np.float64)
    v_w = np.zeros(N_TOTAL, dtype=np.float64)

    def step_ode(t_start: float, t_end: float, n_sub: int) -> None:
        nonlocal q_t, q_w, v_t, v_w
        dt = (t_end - t_start) / float(n_sub)
        if dt <= 0.0:
            return
        for s_i in range(n_sub):
            ts = t_start + (s_i + 1) * dt
            ft, fw, *_ = _wave_forcing(fib, ts)
            at = omega2 * (ft - q_t) - damp2 * v_t
            aw = omega2 * (fw - q_w) - damp2 * v_w
            v_t += at * dt
            v_w += aw * dt
            q_t += v_t * dt
            q_w += v_w * dt

    step_ode(float(sim_t_curve[0]) - 1.50, float(sim_t_curve[0]), n_sub=108)

    u_nodes = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    s_profile = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.28
    worst_arc, worst_core, worst_floor, min_y_all = 0.0, 0.0, 0.0, 1.0e9
    bend_e = np.zeros(n_out, dtype=np.float64)
    tip_spd = np.zeros(n_out, dtype=np.float64)
    u_a1_arr = np.zeros(n_out, dtype=np.float64)
    u_c1_arr = np.zeros(n_out, dtype=np.float64)

    prev_ts = float(sim_t_curve[0])
    with nodes_path.open("wb") as nf:
        for f_idx in range(n_out):
            ts = float(sim_t_curve[f_idx])
            if f_idx > 0:
                step_ode(prev_ts, ts, n_sub=3)
            prev_ts = ts
            xyzt, arc_err, core_pen, floor_pen, min_y = _eval_ode_frame(fib, q_t, q_w, ts, u_nodes, s_profile)
            worst_arc = max(worst_arc, arc_err)
            worst_core = max(worst_core, core_pen)
            worst_floor = max(worst_floor, floor_pen)
            min_y_all = min(min_y_all, min_y)
            bend_e[f_idx] = float(np.mean(q_t * q_t + q_w * q_w))
            tip_spd[f_idx] = float(np.mean(np.hypot(v_t, v_w)))
            u_a1_arr[f_idx] = (ts * OMEGA_AMBER) % FOUR_PI
            u_c1_arr[f_idx] = (-ts * OMEGA_CYAN + 1.05 * math.pi) % FOUR_PI
            pack_cybrvybe_nodes(xyzt).tofile(nf)
            if n_out > 1 and (f_idx == 0 or (f_idx + 1) % 90 == 0 or f_idx == n_out - 1):
                print(
                    f"    [bake f={f_idx:3d}/{n_out}] sim_t={ts:.2f}s arc_err={worst_arc:.2e} "
                    f"core_pen={worst_core:.3f}mm floor_pen={worst_floor:.3f}mm min_y={min_y_all:.1f}mm",
                    flush=True,
                )

    print(
        f"    Baked {n_out} ODE frame(s) in {time.perf_counter() - t1:.2f}s | "
        f"arc_err={worst_arc:.2e}, core_pen={worst_core:.3f}mm, floor_pen={worst_floor:.3f}mm, min_tip_y={min_y_all:.1f}mm",
        flush=True,
    )
    if not np.isfinite(worst_arc) or worst_arc > 1.0e-6:
        raise RuntimeError(f"Arc-length invariance violated: {worst_arc}")
    if worst_core >= 0.01:
        raise RuntimeError(f"Core penetration violation: {worst_core:.3f} mm")
    if worst_floor >= 0.01 or min_y_all < 80.0:
        raise RuntimeError(f"Floor clearance violation: min_y={min_y_all:.1f}mm pen={worst_floor:.3f}mm")

    collisions = _detect_collision_times(sim_t_curve, FPS) if not lookdev else []
    if not lookdev:
        np.savez(
            tel_path,
            sim_t=sim_t_curve,
            bend_energy=bend_e,
            tip_speed=tip_spd,
            u_a1=u_a1_arr,
            u_c1=u_c1_arr,
            collision_times=np.asarray(collisions, dtype=np.float64),
        )
        print(f"    Detected {len(collisions)} 4*pi wave collisions at video_t={collisions}", flush=True)

    meta = {
        "version": STAGE_VERSION,
        "stage_version": STAGE_VERSION,
        "total_frames": n_out,
        "fps": FPS,
        "total_fibers": N_TOTAL,
        "fine_fibers": N_FINE,
        "hero_relays": N_HERO,
        "max_arc_length_rel_err": worst_arc,
        "worst_core_pen_mm": worst_core,
        "worst_floor_pen_mm": worst_floor,
        "min_y_mm": min_y_all,
        "collision_times": collisions,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bin_path, nodes_path, hdri_path, tex_dir, tel_path, meta


# ==============================================================================
# 6 Collision-Free Kino Cameras
# ==============================================================================

def _gimbal_drift(t_sec: float, amp: float = 0.004) -> tuple[float, float, float]:
    return (
        amp * math.sin(0.83 * t_sec + 0.4),
        amp * 0.7 * math.sin(1.17 * t_sec + 1.9),
        amp * math.cos(0.67 * t_sec + 0.8),
    )


def _camera_for_channel(
    channel: str,
    u: float,
    t_sec: float,
    sim_t: float,
    *,
    lookdev: bool = False,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float, float, float]:
    """Return (pos, tgt, focal_mm, fstop, focus_dist, env_int, ev)."""
    s = smooth01(u)
    dx, dy, dz = _gimbal_drift(t_sec)
    center = (ORIGIN_X, SCALE * MOBIUS_CENTER_Y_MM, 0.0)

    if channel == "hero":
        ang = -0.90 + 1.45 * s
        rad = 6.05 - 0.70 * s
        pos = (ORIGIN_X + rad * math.sin(ang) + dx, 1.85 + 1.25 * s + dy, rad * math.cos(ang) + dz)
        tgt = (ORIGIN_X, 2.18, 0.0)
        return pos, tgt, 27.0, 2.8, math.dist(pos, tgt) * 0.96, 3200.0, 0.52

    if channel == "macro":
        # Razor-sharp grazing 45mm f/3.2 rail & cleaved-tip macro tracking the molten-amber wave crest.
        # Uses guaranteed orthogonal radial-out + world-up + tangent offsets (never canceled by Mobius normal flip).
        u_focus = (sim_t * OMEGA_AMBER - 0.14) % FOUR_PI
        pt_c = np.asarray(_mobius_world_pt(u_focus, 0.0), dtype=np.float64)
        tgt_a = np.asarray(_mobius_world_pt(u_focus, 34.0), dtype=np.float64)
        tip_focus = np.asarray(_mobius_world_pt(u_focus, 58.0), dtype=np.float64)
        wt = np.asarray(_mobius_world_dir(u_focus, "tangent"), dtype=np.float64)
        rad_out = unit(np.array([pt_c[0] - center[0], 0.0, pt_c[2] - center[2]], dtype=np.float64))
        pos_a = pt_c + 2.35 * rad_out + np.array([0.0, 0.65, 0.0], dtype=np.float64) - 1.45 * wt
        pos_a[1] = max(pos_a[1], 0.72)
        pos = (float(pos_a[0] + dx * 0.3), float(pos_a[1] + dy * 0.3), float(pos_a[2] + dz * 0.3))
        tgt = (float(tgt_a[0]), float(tgt_a[1]), float(tgt_a[2]))
        f_dist = math.dist(pos, (float(tip_focus[0]), float(tip_focus[1]), float(tip_focus[2])))
        return pos, tgt, 45.0, 3.2, f_dist, 3400.0, 0.48

    if channel == "rider":
        # FPV optical-fiber canyon coaster gliding low above the glowing upper-arc crest.
        u_cam = -0.35 + 2.35 * s
        pos_base = _mobius_world_pt(u_cam, 128.0)
        pos = (pos_base[0] + dx * 0.5, pos_base[1] + dy * 0.5, pos_base[2] + dz * 0.5)
        tgt = _mobius_world_pt(u_cam + 0.72, 62.0)
        return pos, tgt, 26.0, 2.8, max(0.9, math.dist(pos, tgt) * 0.82), 3350.0, 0.56

    if channel == "aperture_glide":
        # Horizontal eye-level dolly looking across the hollow glowing Mobius loop (never top-down).
        s_loc = 0.55 if lookdev else smooth01((t_sec - 4.20) / 3.60)
        ang = -0.34 + 0.18 * s_loc
        rad = 4.65 - 1.55 * s_loc
        pos_y = 2.02 + 0.34 * s_loc
        pos = (ORIGIN_X + rad * math.sin(ang) + dx * 0.4, pos_y + dy * 0.4, rad * math.cos(ang) + dz * 0.4)
        tgt = (ORIGIN_X + 0.12, 2.42, -1.60)
        f_dist = math.dist(pos, (ORIGIN_X, 2.38, 0.2))
        return pos, tgt, 34.0, 2.4, f_dist, 3350.0, 0.54

    if channel == "floor":
        # Ultra-low wet honed-basalt floor skim catching the plinth & hovering glowing reflection.
        ang = -2.15 + 0.88 * s
        rad = 5.45 - 0.75 * s
        pos = (ORIGIN_X + rad * math.sin(ang) + dx, 0.42 + 0.12 * s + dy * 0.25, rad * math.cos(ang) + dz)
        tgt = (ORIGIN_X, 1.72, 0.0)
        return pos, tgt, 22.0, 2.8, math.dist(pos, tgt) * 0.94, 3400.0, 0.60

    # twist_sweep: eye-level horizontal sweep around the 90-degree vertical titanium/copper twist neck.
    tgt = _mobius_world_pt(math.pi * 0.96, 0.0)
    a_sw = 0.0 if lookdev else (-0.42 + 0.84 * s)
    d_sw = 2.55 - 0.35 * s
    pos = (
        tgt[0] - d_sw * math.cos(a_sw) + dx * 0.4,
        tgt[1] + 0.08 + 0.26 * s + dy * 0.4,
        tgt[2] + d_sw * math.sin(a_sw) + dz * 0.4,
    )
    return pos, tgt, 42.0, 2.4, math.dist(pos, tgt), 3400.0, 0.54


def _format_track_line(label: str, cam, frame_idx: int, sim_t: float) -> str:
    pos, tgt, focal, fstop, focus, env_int, ev = cam
    return (
        f"{label} {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} "
        f"{tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
        f"{focal:.2f} {fstop:.2f} {focus:.4f} {frame_idx} {sim_t:.5f} {ev:.3f} "
        f"0.3000 0.8500 0.4200 0.0 1.000 1.000 1.000 {env_int:.1f} 0.00"
    )


def run_renderer(
    adapter_exe: Path,
    track_path: Path,
    rgba_path: Path,
    bin_path: Path,
    nodes_path: Path,
    hdri_path: Path,
    tex_dir: Path,
    width: int,
    height: int,
    upscaler: str,
    scale: float,
    bounces: int,
) -> list[float]:
    cmd = [
        str(adapter_exe),
        str(track_path),
        str(width),
        str(height),
        "1",
        str(rgba_path),
        str(bin_path),
        "0",
        str(nodes_path),
        str(hdri_path),
        "--upscaler",
        upscaler,
        "--scale",
        f"{scale:.2f}",
        "--style",
        "mobius",
        "--bounces",
        str(bounces),
        "--tex-dir",
        str(tex_dir),
        "--direct-frame",
        "--no-tiling",
    ]
    print(f"[render] {track_path.name} ({width}x{height} scale={scale:.2f} b={bounces})", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=adapter_exe.parent)
    ms_list: list[float] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith(("LOADED", "CYBER_TEXTURES", "DLSS_CAPS", "[VRAM]", "ERROR")):
            print("    " + line, flush=True)
        elif line.startswith("FRAME "):
            for p in line.split():
                if p.startswith("ms="):
                    ms_list.append(float(p[3:]))
            if len(ms_list) <= 3 or len(ms_list) % 60 == 0:
                print("    " + line, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"film-grass.exe exited with code {rc}")
    return ms_list


def make_contact_sheet(images: list[tuple[str, np.ndarray]], out_path: Path, cols: int = 3) -> None:
    if not images:
        return
    h, w = images[0][1].shape[:2]
    tw, th = 640, int(round(640 * h / w))
    rows = math.ceil(len(images) / cols)
    sheet = np.full((rows * th, cols * tw, 3), 8, dtype=np.uint8)
    for i, (label, bgr) in enumerate(images):
        r, c = divmod(i, cols)
        tile = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, th - 30), (tw, th), (6, 10, 18), -1)
        safe_lbl = label.encode("ascii", errors="replace").decode("ascii")
        cv2.putText(tile, safe_lbl, (12, th - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (218, 240, 250), 1, cv2.LINE_AA)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def _cinema_shot_for_frame(fi: int) -> str:
    for f0, f1, key in CINEMA_CUTS:
        if f0 <= fi < f1:
            return key
    return CINEMA_CUTS[-1][2]


def _build_cinema_track(sim_t_curve: np.ndarray, *, include_hero: bool = True) -> tuple[list[str], list[int]]:
    lines: list[str] = []
    frame_to_slot: list[int] = [-1] * TOTAL_FRAMES
    slot = 0
    for cut_i, (f0, f1, key) in enumerate(CINEMA_CUTS):
        if key == "hero" and not include_hero:
            # In --cut both, hero reads directly from the continuous 1080p Hero pass.
            continue
        c0 = _camera_for_channel(key, f0 / max(1, TOTAL_FRAMES - 1), f0 / FPS, float(sim_t_curve[f0]))
        for _ in range(PREROLL_FRAMES):
            lines.append(_format_track_line(f"PREROLL_cut{cut_i}_{key}", c0, f0, float(sim_t_curve[f0])))
            slot += 1
        for fi in range(f0, f1):
            cam = _camera_for_channel(key, fi / max(1, TOTAL_FRAMES - 1), fi / FPS, float(sim_t_curve[fi]))
            lines.append(_format_track_line(f"cut{cut_i}_{key}", cam, fi, float(sim_t_curve[fi])))
            frame_to_slot[fi] = slot
            slot += 1
    return lines, frame_to_slot


def _build_hero_track(sim_t_curve: np.ndarray) -> list[str]:
    lines: list[str] = []
    c0 = _camera_for_channel("hero", 0.0, 0.0, float(sim_t_curve[0]))
    for _ in range(PREROLL_FRAMES):
        lines.append(_format_track_line("PREROLL_hero", c0, 0, float(sim_t_curve[0])))
    for fi in range(TOTAL_FRAMES):
        cam = _camera_for_channel("hero", fi / max(1, TOTAL_FRAMES - 1), fi / FPS, float(sim_t_curve[fi]))
        lines.append(_format_track_line("hero", cam, fi, float(sim_t_curve[fi])))
    return lines


def _build_intercept_secondary_track(key: str, sim_t_curve: np.ndarray) -> tuple[list[str], dict[int, int]]:
    lines: list[str] = []
    frame_to_slot: dict[int, int] = {}
    slot = 0
    c0 = _camera_for_channel(key, INTERCEPT_ACTIVE_F0 / max(1, TOTAL_FRAMES - 1), INTERCEPT_ACTIVE_F0 / FPS, float(sim_t_curve[INTERCEPT_ACTIVE_F0]))
    for _ in range(PREROLL_FRAMES):
        lines.append(_format_track_line(f"PREROLL_intercept_{key}", c0, INTERCEPT_ACTIVE_F0, float(sim_t_curve[INTERCEPT_ACTIVE_F0])))
        slot += 1
    for fi in range(INTERCEPT_ACTIVE_F0, INTERCEPT_ACTIVE_F1 + 1):
        cam = _camera_for_channel(key, fi / max(1, TOTAL_FRAMES - 1), fi / FPS, float(sim_t_curve[fi]))
        lines.append(_format_track_line(f"intercept_{key}", cam, fi, float(sim_t_curve[fi])))
        frame_to_slot[fi] = slot
        slot += 1
    return lines, frame_to_slot


def _audit_loudness(mp4_path: Path) -> str:
    cmd = ["ffmpeg", "-nostats", "-i", str(mp4_path), "-af", "ebur128=peak=true", "-f", "null", "-"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    summary = []
    for line in res.stdout.splitlines():
        if any(k in line for k in ("I:", "LRA:", "Peak:")) and ("LUFS" in line or "LU" in line or "dBFS" in line):
            summary.append(line.strip())
    return " | ".join(summary[-3:])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Standalone Cybernetic Fiber-Optic Mobius showcase powered by cybr-grass.")
    ap.add_argument("--mode", choices=("lookdev", "master"), default="lookdev")
    ap.add_argument("--cut", choices=("cinema", "both"), default="cinema")
    ap.add_argument("--upscaler", choices=("rr", "sr", "tsr"), default="rr")
    ap.add_argument("--scale", type=float, default=0.75)
    ap.add_argument("--bounces", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--adapter", type=Path, default=None, help="Path to optional CybrVybe film-grass.exe adapter.")
    ap.add_argument("--hdri", type=Path, default=None)
    ap.add_argument("--audio-stems", type=Path, default=None)
    ap.add_argument("--score-wav", type=Path, default=None)
    ap.add_argument("--score-offset", type=float, default=26.0)
    ap.add_argument("--export-ply", type=Path, default=None, help="Write standalone binary .ply preview and exit.")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--rebuild-ode", action="store_true")
    ap.add_argument("--bake-only", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    ap.add_argument("--cleanup-rgba", action="store_true")
    args = ap.parse_args(argv)

    if args.export_ply is not None:
        ply_path = export_mobius_preview_ply(args.export_ply)
        print(f"Exported standalone Mobius preview PLY: {ply_path} ({ply_path.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)
        return 0

    out_dir = args.out_dir
    cache_dir = out_dir / "cache"
    default_hdri = cache_dir / "mobius_studio_2k.hdr"
    width, height = 1920, 1080
    adapter_exe: Path | None = None
    if not args.bake_only and not args.encode_only:
        adapter_exe = resolve_adapter_exe(args.adapter)
        if adapter_exe is None:
            print(
                "CybrVybe adapter (film-grass.exe) not found. Pass --adapter <path>, set CYBR_GRASS_ADAPTER, "
                "or run standalone with --export-ply / --bake-only.",
                file=sys.stderr,
            )
            return 1

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path, nodes_path, hdri_path, tex_dir, tel_path, _meta = bake_mobius_assets(
        force=args.rebuild, lookdev=(args.mode == "lookdev"), rebuild_ode=args.rebuild_ode, out_dir=out_dir
    )
    if args.bake_only:
        return 0
    if args.hdri is not None:
        hdri_path = args.hdri
    elif default_hdri.is_file():
        hdri_path = default_hdri

    if args.mode == "lookdev":
        assert adapter_exe is not None
        track_p = cache_dir / "track_lookdev_v4.txt"
        rgba_p = cache_dir / "frames_lookdev_v4.rgba"
        lines, keep_mask, labels = [], [], []
        for s_name in LOOKDEV_SHOTS:
            cam = _camera_for_channel(s_name, 0.45, 2.25, 2.25, lookdev=True)
            for _ in range(PREROLL_FRAMES):
                lines.append(_format_track_line(f"PREROLL_{s_name}", cam, 0, 2.25))
                keep_mask.append(False)
                labels.append(s_name)
            lines.append(_format_track_line(s_name, cam, 0, 2.25))
            keep_mask.append(True)
            labels.append(s_name)
        track_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        t0 = time.perf_counter()
        ms = run_renderer(adapter_exe, track_p, rgba_p, bin_path, nodes_path, hdri_path, tex_dir, width, height, args.upscaler, args.scale, args.bounces)
        avg_ms = float(np.mean(ms)) if ms else 0.0
        p95_ms = float(np.percentile(ms, 95)) if ms else 0.0
        print(
            f"    Lookdev V4 complete: {len(lines)} frames @ {width}x{height} scale={args.scale:.2f} b={args.bounces} "
            f"(avg {avg_ms:.2f} ms / {1000.0 / max(1e-3, avg_ms):.2f} fps GPU, p95 {p95_ms:.2f} ms, wall {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        raw = np.memmap(rgba_p, dtype=np.uint8, mode="r", shape=(len(lines), height, width, 4))
        sub_dir = out_dir / "lookdev"
        sub_dir.mkdir(parents=True, exist_ok=True)
        tiles: list[tuple[str, np.ndarray]] = []
        for idx, (keep, lbl) in enumerate(zip(keep_mask, labels)):
            if not keep:
                continue
            bgr = cv2.cvtColor(np.array(raw[idx, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(sub_dir / f"{lbl}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            tiles.append((lbl, bgr))
        make_contact_sheet(tiles, sub_dir / "lookdev_sheet.jpg", cols=3)
        print(f"Saved V4 lookdev stills + sheet to {sub_dir}", flush=True)
        return 0

    # Master V4 render: flagship Cinema cut alone (--cut cinema) or Cinema + Breath-Intercept (--cut both).
    want_both = args.cut == "both"
    tel_npz = np.load(tel_path)
    sim_t_curve = tel_npz["sim_t"].astype(np.float64)
    u_a1_arr = tel_npz["u_a1"].astype(np.float64)
    u_c1_arr = tel_npz["u_c1"].astype(np.float64)
    collisions = tel_npz["collision_times"].astype(np.float64)
    speed_mult = np.gradient(sim_t_curve) * float(FPS)

    cinema_track = cache_dir / "track_cinema_v4.txt"
    cinema_rgba = cache_dir / "frames_cinema_v4.rgba"
    cinema_lines, cinema_slot_map = _build_cinema_track(sim_t_curve, include_hero=not want_both)
    cinema_track.write_text("\n".join(cinema_lines) + "\n", encoding="utf-8")
    expected_cinema_bytes = len(cinema_lines) * width * height * 4

    hero_track = cache_dir / "track_hero_v4.txt"
    hero_rgba = cache_dir / "frames_hero_v4.rgba"
    hero_lines: list[str] = []
    expected_hero_bytes = 0
    intercept_specs: dict[str, tuple[Path, Path, int, dict[int, int]]] = {}
    if want_both:
        hero_lines = _build_hero_track(sim_t_curve)
        hero_track.write_text("\n".join(hero_lines) + "\n", encoding="utf-8")
        expected_hero_bytes = len(hero_lines) * width * height * 4
        for key in INTERCEPT_SECONDARY_KEYS:
            tp = cache_dir / f"track_intercept_{key}_v4.txt"
            rp = cache_dir / f"frames_intercept_{key}_v4.rgba"
            i_lines, slot_map = _build_intercept_secondary_track(key, sim_t_curve)
            tp.write_text("\n".join(i_lines) + "\n", encoding="utf-8")
            intercept_specs[key] = (tp, rp, len(i_lines), slot_map)

    if not args.encode_only:
        assert adapter_exe is not None
        t_all = time.perf_counter()
        if not args.rebuild and cinema_rgba.is_file() and cinema_rgba.stat().st_size == expected_cinema_bytes:
            print(f"[cache] Reusing {cinema_rgba.name} ({len(cinema_lines)} slots, {expected_cinema_bytes / (1024 * 1024):.1f} MiB)", flush=True)
        else:
            ms_c = run_renderer(adapter_exe, cinema_track, cinema_rgba, bin_path, nodes_path, hdri_path, tex_dir, width, height, args.upscaler, args.scale, args.bounces)
            if cinema_rgba.stat().st_size != expected_cinema_bytes:
                raise RuntimeError(f"Cinema RGBA size mismatch: {cinema_rgba.stat().st_size} != {expected_cinema_bytes}")
            if ms_c:
                pass_lbl = "Cinema cuts 0-4" if want_both else "Cinema all 6 cuts"
                print(
                    f"    Pass A ({pass_lbl}): {len(cinema_lines)} slots, avg {np.mean(ms_c):.2f} ms "
                    f"({1000.0 / np.mean(ms_c):.2f} fps), p95 {np.percentile(ms_c, 95):.2f} ms",
                    flush=True,
                )

        if want_both:
            if not args.rebuild and hero_rgba.is_file() and hero_rgba.stat().st_size == expected_hero_bytes:
                print(f"[cache] Reusing {hero_rgba.name} ({len(hero_lines)} slots, {expected_hero_bytes / (1024 * 1024):.1f} MiB)", flush=True)
            else:
                ms_h = run_renderer(adapter_exe, hero_track, hero_rgba, bin_path, nodes_path, hdri_path, tex_dir, width, height, args.upscaler, args.scale, args.bounces)
                if hero_rgba.stat().st_size != expected_hero_bytes:
                    raise RuntimeError(f"Hero RGBA size mismatch: {hero_rgba.stat().st_size} != {expected_hero_bytes}")
                if ms_h:
                    print(
                        f"    Pass B (Hero continuous): {len(hero_lines)} slots, avg {np.mean(ms_h):.2f} ms "
                        f"({1000.0 / np.mean(ms_h):.2f} fps), p95 {np.percentile(ms_h, 95):.2f} ms",
                        flush=True,
                    )

            for key in INTERCEPT_SECONDARY_KEYS:
                tp, rp, n_slots, _smap = intercept_specs[key]
                expected_b = n_slots * INTERCEPT_W * INTERCEPT_H * 4
                if not args.rebuild and rp.is_file() and rp.stat().st_size == expected_b:
                    print(f"[cache] Reusing {rp.name} ({n_slots} slots, {expected_b / (1024 * 1024):.1f} MiB)", flush=True)
                    continue
                ms_r = run_renderer(adapter_exe, tp, rp, bin_path, nodes_path, hdri_path, tex_dir, INTERCEPT_W, INTERCEPT_H, args.upscaler, args.scale, args.bounces)
                if rp.stat().st_size != expected_b:
                    raise RuntimeError(f"Intercept {key} RGBA size mismatch: {rp.stat().st_size} != {expected_b}")
                if ms_r:
                    print(
                        f"    Pass C ({key} 960x540): {n_slots} slots, avg {np.mean(ms_r):.2f} ms "
                        f"({1000.0 / np.mean(ms_r):.2f} fps)",
                        flush=True,
                    )

        print(f"    All V4 GPU render passes completed in {time.perf_counter() - t_all:.1f}s", flush=True)
        if args.render_only:
            return 0
    else:
        if not cinema_rgba.is_file() or cinema_rgba.stat().st_size != expected_cinema_bytes:
            raise RuntimeError(f"Missing or wrong-sized cinema RGBA buffer: {cinema_rgba}")
        if want_both:
            if not hero_rgba.is_file() or hero_rgba.stat().st_size != expected_hero_bytes:
                raise RuntimeError(f"Missing or wrong-sized hero RGBA buffer: {hero_rgba}")
            for key, (_tp, rp, n_slots, _smap) in intercept_specs.items():
                exp = n_slots * INTERCEPT_W * INTERCEPT_H * 4
                if not rp.is_file() or rp.stat().st_size != exp:
                    raise RuntimeError(f"Missing or wrong-sized intercept {key} RGBA buffer: {rp}")
        print("[encode-only] Reusing verified V4 GPU RGBA buffer(s).", flush=True)

    # Project live wave-crest coordinates for telemetry-locked musical scoring (& reticle in --cut both).
    amber_pan_c = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    cyan_pan_c = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    amber_dist_c = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    cyan_dist_c = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    amber_pan_h = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    cyan_pan_h = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    amber_dist_h = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    cyan_dist_h = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    amber_px_h = np.zeros(TOTAL_FRAMES, dtype=np.float64)
    amber_py_h = np.zeros(TOTAL_FRAMES, dtype=np.float64)

    for fi in range(TOTAL_FRAMES):
        u_f = fi / max(1, TOTAL_FRAMES - 1)
        t_f = fi / FPS
        ts = float(sim_t_curve[fi])
        pa = _mobius_world_pt(float(u_a1_arr[fi]), 28.0)
        pc = _mobius_world_pt(float(u_c1_arr[fi]), 28.0)

        cam_c = _camera_for_channel(_cinema_shot_for_frame(fi), u_f, t_f, ts)
        _, _, da_c, xa_c = project_world_to_screen(pa, cam_c[0], cam_c[1], cam_c[2], width, height)
        _, _, dc_c, xc_c = project_world_to_screen(pc, cam_c[0], cam_c[1], cam_c[2], width, height)
        amber_pan_c[fi], amber_dist_c[fi] = xa_c, max(1.5, da_c)
        cyan_pan_c[fi], cyan_dist_c[fi] = xc_c, max(1.5, dc_c)

        if want_both:
            cam_h = _camera_for_channel("hero", u_f, t_f, ts)
            px_a, py_a, da_h, xa_h = project_world_to_screen(pa, cam_h[0], cam_h[1], cam_h[2], width, height)
            _, _, dc_h, xc_h = project_world_to_screen(pc, cam_h[0], cam_h[1], cam_h[2], width, height)
            amber_pan_h[fi], amber_dist_h[fi] = xa_h, max(1.5, da_h)
            cyan_pan_h[fi], cyan_dist_h[fi] = xc_h, max(1.5, dc_h)
            amber_px_h[fi], amber_py_h[fi] = px_a, py_a

    cut_times = [f0 / float(FPS) for f0, _f1, _k in CINEMA_CUTS[1:]]
    tel_cinema = {
        "bend_energy": tel_npz["bend_energy"],
        "tip_speed": tel_npz["tip_speed"],
        "amber_pan": amber_pan_c,
        "cyan_pan": cyan_pan_c,
        "amber_dist": amber_dist_c,
        "cyan_dist": cyan_dist_c,
        "collision_times": collisions,
    }

    cinema_wav = cache_dir / "mobius_v4_cinema.wav"
    c_stats = synthesize_mobius_soundtrack(
        tel_cinema, DURATION_S, cinema_wav,
        cut_times=cut_times, stems_dir=args.audio_stems,
        score_wav=args.score_wav, score_offset_s=args.score_offset, drop_time_s=7.62,
    )
    print(f"    Audio Cinema   : {c_stats}", flush=True)

    cinema_mm = np.memmap(cinema_rgba, dtype=np.uint8, mode="r", shape=(len(cinema_lines), height, width, 4))
    hero_mm = np.memmap(hero_rgba, dtype=np.uint8, mode="r", shape=(len(hero_lines), height, width, 4)) if want_both else None

    cinema_mp4 = out_dir / "cybr_grass_mobius_v4_cinema.mp4"
    sample_idx = (16, 42, 76, 128, 158, 183, 218, 246, 272, 294, 322, 348)
    cinema_tiles: list[tuple[str, np.ndarray]] = []

    def cinema_gen():
        for fi in range(TOTAL_FRAMES):
            slot = cinema_slot_map[fi]
            if slot < 0:
                assert hero_mm is not None
                rgb = np.array(hero_mm[PREROLL_FRAMES + fi, :, :, :3], copy=True)
            else:
                rgb = np.array(cinema_mm[slot, :, :, :3], copy=True)
            bgr = apply_cinema_halation(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if fi in sample_idx:
                shot = _cinema_shot_for_frame(fi)
                cinema_tiles.append((f"f={fi:03d} | {shot} | {fi / FPS:.2f}s | {speed_mult[fi]:.2f}x", bgr.copy()))
            yield bgr

    def _valid_mp4_duration(path: Path, expected_s: float = DURATION_S) -> bool:
        if not path.is_file() or path.stat().st_size < 1_000_000:
            return False
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        try:
            return res.returncode == 0 and abs(float(res.stdout.strip()) - expected_s) < 0.25
        except ValueError:
            return False

    if args.encode_only and _valid_mp4_duration(cinema_mp4):
        print(f"[encode-only] Reusing verified {cinema_mp4.name} and sampling contact-sheet tiles.", flush=True)
        cap = cv2.VideoCapture(str(cinema_mp4))
        for fi in sample_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok_f, bgr_f = cap.read()
            if ok_f:
                shot = _cinema_shot_for_frame(fi)
                cinema_tiles.append((f"f={fi:03d} | {shot} | {fi / FPS:.2f}s | {speed_mult[fi]:.2f}x", bgr_f))
        cap.release()
    else:
        print("[encode] Encoding cybr_grass_mobius_v4_cinema.mp4...", flush=True)
        encode_muxed_video(cinema_gen(), cinema_wav, cinema_mp4, width, height, FPS, crf=15)

    cinema_sheet = out_dir / "cybr_grass_mobius_v4_cinema_sheet.jpg"
    make_contact_sheet(cinema_tiles, cinema_sheet, cols=4)
    print(f"    Cinema    MP4: {cinema_mp4.stat().st_size / (1024 * 1024):.1f} MiB | {_audit_loudness(cinema_mp4)}", flush=True)

    intercept_mms: dict[str, tuple[dict[int, int], np.memmap]] = {}
    if want_both:
        from cybr_grass.motion_design import _INTERCEPT_FRAGMENTS

        burn_cues = intercept_burn_cues(DURATION_S)
        burn_times = [tc for tc, _p in burn_cues]
        tel_intercept = {
            "bend_energy": tel_npz["bend_energy"],
            "tip_speed": tel_npz["tip_speed"],
            "amber_pan": amber_pan_h,
            "cyan_pan": cyan_pan_h,
            "amber_dist": amber_dist_h,
            "cyan_dist": cyan_dist_h,
            "collision_times": collisions,
        }
        intercept_wav = cache_dir / "mobius_v4_intercept.wav"
        i_stats = synthesize_mobius_soundtrack(
            tel_intercept, DURATION_S, intercept_wav,
            pane_cues=burn_cues, cut_times=cut_times, stems_dir=args.audio_stems,
            score_wav=args.score_wav, score_offset_s=args.score_offset, drop_time_s=7.62,
        )
        print(f"    Audio Intercept: {i_stats}", flush=True)

        intercept_mms = {
            key: (smap, np.memmap(rp, dtype=np.uint8, mode="r", shape=(n_slots, INTERCEPT_H, INTERCEPT_W, 4)))
            for key, (_tp, rp, n_slots, smap) in intercept_specs.items()
        }
        intercept_mp4 = out_dir / "cybr_grass_mobius_v4_intercept.mp4"
        intercept_tiles: list[tuple[str, np.ndarray]] = []

        def intercept_gen():
            assert hero_mm is not None
            for fi in range(TOTAL_FRAMES):
                t_cur = fi / float(FPS)
                hero_rgb = np.array(hero_mm[PREROLL_FRAMES + fi, :, :, :3], copy=True)
                feeds: dict[str, np.ndarray] = {
                    "hero": apply_cinema_halation(cv2.cvtColor(hero_rgb, cv2.COLOR_RGB2BGR)),
                }
                if INTERCEPT_ACTIVE_F0 <= fi <= INTERCEPT_ACTIVE_F1:
                    active_keys = {fk for fk, (ta, tb), *_rest in _INTERCEPT_FRAGMENTS if ta < t_cur < tb}
                    for key in active_keys:
                        if key not in intercept_mms:
                            continue
                        smap, mm = intercept_mms[key]
                        if fi in smap:
                            in_rgb = np.array(mm[smap[fi], :, :, :3], copy=True)
                            feeds[key] = apply_cinema_halation(
                                cv2.cvtColor(in_rgb, cv2.COLOR_RGB2BGR), strength=0.18, streak_strength=0.05
                            )
                crest = (float(amber_px_h[fi]), float(amber_py_h[fi])) if amber_dist_h[fi] > 0.5 else None
                comp = compose_intercept_frame(
                    feeds, fi, TOTAL_FRAMES, FPS,
                    amber_xy=crest, burn_times=burn_times, width=width, height=height,
                )
                if fi in sample_idx:
                    intercept_tiles.append((f"f={fi:03d} | intercept | {fi / FPS:.2f}s | {speed_mult[fi]:.2f}x", comp.copy()))
                yield comp

        print("[encode] Encoding cybr_grass_mobius_v4_intercept.mp4...", flush=True)
        encode_muxed_video(intercept_gen(), intercept_wav, intercept_mp4, width, height, FPS, crf=15)
        intercept_sheet = out_dir / "cybr_grass_mobius_v4_intercept_sheet.jpg"
        make_contact_sheet(intercept_tiles, intercept_sheet, cols=4)
        print(f"    Intercept MP4: {intercept_mp4.stat().st_size / (1024 * 1024):.1f} MiB | {_audit_loudness(intercept_mp4)}", flush=True)
        print(f"    Saved contact sheets: {cinema_sheet.name}, {intercept_sheet.name}", flush=True)
    else:
        print(f"    Saved contact sheet: {cinema_sheet.name}", flush=True)

    if args.cleanup_rgba:
        del cinema_mm, hero_mm, intercept_mms
        cleanup_paths = [cinema_rgba, cache_dir / "frames_lookdev_v4.rgba"]
        if want_both:
            cleanup_paths.append(hero_rgba)
            cleanup_paths.extend(rp for _tp, rp, _ns, _sm in intercept_specs.values())
        for p_rm in cleanup_paths:
            if p_rm.is_file():
                p_rm.unlink()
                print(f"    [cleanup] Removed {p_rm.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
