# cybr-mobius

**Standalone cybernetic fiber-optic Möbius strip cinema showcase powered by [`cybr-grass`](https://github.com/cybrdelic/cybr-grass).**

Pulls `cybr-grass` directly from GitHub via `pyproject.toml` (`cybr-grass @ git+https://github.com/cybrdelic/cybr-grass.git`), with **zero hardcoded paths**, a pure-standalone binary `.ply` geometry export & 72 Hz ODE baker (no `cybrvybe-engine` required), and optional CybrVybe RT + DLSS 4.5 Ray Reconstruction rendering for full `1080p 24 fps` masters.

---

## Flagship Showcase — V4 Cinema Director's Cut

`36,000` hair-fine cleaved smoked-quartz optical glass filaments (`34,000` fine `pages=1` + `2,000` hero relay spires `pages=2` with brushed champagne-gold ferrules) planted with area-preserving blue-noise Jacobian sampling across the full `4π` single-sided surface of a hovering, watertight CNC dual-rail anodized-titanium Möbius core with inlaid copper edge rails (`6,400` verts / `12,800` tris, `0` non-manifold edges), inside a dark curved obsidian rotunda cyclorama with `4` overhead softbox arcs and a copper-inlaid stator plinth.

Driven by a `72 Hz` per-fiber 2nd-order elastic cantilever ODE solver (`arc_err = 2.35e-14`, core/floor penetration `0.000 mm`, min tip `120.5 mm`, `9` detected `4π` wave collisions) with PCHIP speed ramping across collisions and 6 beat-locked eye-level/macro Kino shots (`macro`, `floor`, `aperture_glide`, `rider`, `twist_sweep`, `hero`).

| **Flagship: V4 Cinema Director's Cut (6 Eye-Level / Macro Cuts)** | **Alternate Cut: Codex Breath-Intercept (Darkroom Optical Collage)** |
|---|---|
| ![Cybernetic fiber-optic Mobius strip V4 cinema director's cut](media/cyber_mobius_cinema.gif) | ![Cybernetic fiber-optic Mobius V4 Breath-Intercept darkroom collage](media/cyber_mobius_intercept.gif) |
| Obsidian rotunda, grazing `45mm` macro, horizontal aperture glide, FPV rider & twist sweep | Full-bleed hero w/ torn contact prints, silver-cyan emulsion, amber burn & scanline sweeps |

![Cybernetic Fiber-Optic Mobius V4 Cinema contact sheet](media/cyber_mobius_cinema_sheet.jpg)

<details>
<summary>Alternate Cut Contact Sheet — Codex Breath-Intercept</summary>

![Cybernetic Fiber-Optic Mobius V4 Breath-Intercept contact sheet](media/cyber_mobius_contact_sheet.jpg)

</details>

See [`docs/V5_KINO_ROADMAP.md`](docs/V5_KINO_ROADMAP.md) for the diagnostic breakdown and 6 planned V5 theatrical Kino upgrades (oculus volumetric god-rays, constructive supernova wave collisions, hair-fine `~50k` filaments + `AgX`, machined ribs, `2.39:1` Cinemascope + camera roll).

---

## Install

Install directly from GitHub (pulls `cybr-grass` automatically):

```powershell
python -m pip install "git+https://github.com/cybrdelic/cybr-mobius.git"
```

Or for local development:

```powershell
git clone https://github.com/cybrdelic/cybr-mobius.git
cd cybr-mobius
python -m pip install -e ".[dev]"
```

If `cybr-grass` is already installed editable in your environment:

```powershell
python -m pip install -e . --no-build-isolation --no-deps
```

---

## Usage

### Standalone Mode (No `cybrvybe-engine` Required)

Export a binary `.ply` mesh preview of the watertight dual-rail Möbius core + stator plinth + sampled fiber geometry directly via `cybr_grass.export_ply`:

```powershell
cybr-mobius --export-ply out/mobius_preview.ply
```

Or bake the full `360`-frame `72 Hz` elastic ODE cache, studio HDRI, and floor PBR maps locally under `--out-dir`:

```powershell
cybr-mobius --mode master --bake-only --out-dir out
```

### Full RT + DLSS 4.5 Ray Reconstruction Render (Optional)

Requires a built `film-grass.exe` adapter from `cybr-grass/integrations/cybrvybe/`. Pass it explicitly via `--adapter`, set `CYBR_GRASS_ADAPTER`, or keep `cybr-grass` as a sibling directory / editable install so it is auto-detected.

By default `--cut cinema` renders **only** the flagship 6-shot Cinema Director's Cut in a single GPU pass (no extra Hero/Intercept passes). Pass `--cut both` to also render the `Breath-Intercept` darkroom collage cut.

```powershell
# Lookdev contact sheet (6 shots)
cybr-mobius --mode lookdev --upscaler rr --scale 0.75 --bounces 4 --adapter path/to/film-grass.exe

# Master V4 Cinema Director's Cut (standalone procedural D-minor score)
cybr-mobius --mode master --cut cinema --upscaler rr --scale 0.75 --bounces 4 --cleanup-rgba

# Master with an external 48 kHz stereo score WAV
cybr-mobius --mode master --cut cinema --score-wav path/to/score.wav --score-offset 26.0 --cleanup-rgba
```

---

## Verification

```powershell
python -m pytest -v
```

Covers clean `cybr_grass` imports, watertight 2-manifold Möbius core topology, rotunda normal orientation, 72 Hz ODE arc-length & core/floor clearance invariants, collision-free camera framing across all 6 shots, and standalone binary `.ply` export.

## License

MIT
