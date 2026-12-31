# V5 Theatrical Kino Roadmap

Diagnostic notes from inspecting the V4 Cinema Director's Cut contact sheet (`media/cyber_mobius_cinema_sheet.jpg`) alongside the rendering shaders in `cybr-grass/integrations/cybrvybe/`.

## Current V4 Bottlenecks

1. **Wave collisions cancel to zero & the `7.62s` drop cuts to dark:** `pulse_signed = np.clip(pulse_amber - pulse_cyan, -1.75, 1.75)` cancels opposing amber and cyan waves during head-on collisions instead of flaring bright, and Cut 3 (`rider`) starts in darkness at `f=183` before the amber crest arrives at `f=246`.
2. **Invisible rotunda & dormant volumetrics:** `sunIntensity = 0.0` leaves the engine's 3D froxel volumetric god-ray pass inactive, and `fogDensity = 0.016` is too thin for spotlight shafts to read, crushing wide frames to pure black.
3. **Thick matchstick fibers & flat highlight clipping:** At `SCALE = 0.008`, `w_mm = 0.22..0.34` yields `3.5–5.4 mm` fine rods and `7–10 mm` hero rods. Paired with `cPulse^2 * 5.2` emission and `ACES` tonemapping, dense crests clip into solid yellow/cyan ribbons instead of dark smoked-quartz filaments with sparkling pinpoint cleaved tips.
4. **Uniform camera grammar:** Zero camera roll (`rollDeg`), medium `f/2.4–3.2` focus, and off-corner framing on `twist_sweep` leave scale cues and mystery under-leveraged.

## 6 High-Leverage V5 Upgrades

### 1. Cathedral Skylight Oculus God-Rays & Mirror-Water Stator Basin
- Aim a high-angle directional sun beam (`sunIntensity ~ 140,000`, `~56°` elevation) straight through the rotunda oculus so built-in 3D froxel volumetrics carve a diagonal Tyndall shaft onto the floating Möbius and elliptical floor pool.
- Raise `fogDensity` (`0.016 → 0.036`) and `godRayStrength` (`0.65 → 1.25`), plus grazing wall-washer rims so the fluted brutalist rotunda reads as a monumental subterranean chamber.
- Add a shallow mirror-black water basin (`roughness ~ 0.018`, subtle concentric ripples) inside the stator plinth ring for crisp liquid reflections beneath the loop.

### 2. Three-Act Drop-Locked Storytelling (`20–24s` Director's Cut)
- **Act I — Mystery & First Ignition (`0.0–5.0s`):** Open in near-darkness with only the oculus beam grazing brushed titanium/copper bevels and faint pilot sparks, pushing through blurred foreground tips via an `85–100mm f/1.4` rack focus as the first molten-amber pulse ignites.
- **Act II — Convergence & Tension (`5.0–7.62s`):** Cut rhythmically on optical ticks through a low mirror-water plinth glide into counter-propagating waves racing toward the vertical twist neck.
- **Act III — Constructive Supernova Drop (`7.62s` exact):** Replace destructive `pulse_amber - pulse_cyan` cancellation with constructive interference so colliding waves detonate into an incandescent platinum-gold shockwave and synchronized light flare on the exact drop frame, hard-cutting into a banked FPV `rider` plunge (`0.28×` PCHIP slow-mo), a dead-center backlit `twist_sweep`, and a grand pullback finale.

### 3. Hair-Fine `~50,000` Cleaved Optical Filaments, Starfield Bokeh & `AgX`
- Halve fiber thickness (`w_mm: 0.11..0.18` fine, `0.24..0.34` hero), increase count to `~50,000`, lengthen to `60–115 mm`, and soften `min_dot` (`0.54 → 0.25`) for fluid, silk-like wave trailing lag.
- Concentrate `~85%` of emission on the cleaved end-facet (`t > splitT`) with stronger per-fiber sparsity so defocused tips form a starfield of bokeh orbs instead of solid ribbons.
- Switch `ToneMapperMode` from `ACES` to `AgX` so incandescent tips roll smoothly into pearlescent white cores.

### 4. Machined Industrial Ribs & Root Micro-Busbars
- Widen the ribbon slightly (`64 → 80 mm`) and add CNC titanium structural ribs / radial cooling slots every `15°`, a recessed micro-busbar glow groove illuminating fiber roots from beneath, and subtle roughness wear for aerospace-instrument macro realism.
- Introduce a subtle slow precession/orbit around the `90°` twist neck so the single-sided topology reads instantaneously.

### 5. `2.39:1` Cinemascope Framing, Camera Roll & 35mm Film Finish
- Frame masters at `2.39:1` (`1920×804` or matted `1920×1080`).
- Add `rollDeg` camera banking (`±14°` on `rider` FPV curves), animated focus pulls, and shallow `f/1.4–1.8` lenses on macro/twist shots.
- Extend `apply_cinema_halation` with warm red-orange film-base halation, subtle cobalt/amber horizontal anamorphic streaks on peak collisions, gentle cool-shadow/warm-highlight split toning, and organic grain.

### 6. Score-Locked Spatial Sound Design
- Select a `20–24s` arc of the score with a genuinely quiet atmospheric Act I build before the drop.
- Layer only clean, motivated tactile accents: a tight `38 Hz` sub-drop locked to the exact `7.62s` supernova frame, faint crystalline glass shimmer on macro focus pulls, and subtle air-rush parallax during the banked FPV flythrough.
