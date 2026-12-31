"""Standalone cybernetic fiber-optic Mobius strip showcase powered by cybr-grass."""

from .cli import (
    CINEMA_CUTS,
    DURATION_S,
    FPS,
    LOOKDEV_SHOTS,
    MOBIUS_CENTER_Y_MM,
    MOBIUS_R_MM,
    MOBIUS_W_MM,
    N_FINE,
    N_HERO,
    N_TOTAL,
    TOTAL_FRAMES,
    bake_mobius_assets,
    export_mobius_preview_ply,
    main,
    resolve_adapter_exe,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CINEMA_CUTS",
    "DURATION_S",
    "FPS",
    "LOOKDEV_SHOTS",
    "MOBIUS_CENTER_Y_MM",
    "MOBIUS_R_MM",
    "MOBIUS_W_MM",
    "N_FINE",
    "N_HERO",
    "N_TOTAL",
    "TOTAL_FRAMES",
    "bake_mobius_assets",
    "export_mobius_preview_ply",
    "main",
    "resolve_adapter_exe",
]
