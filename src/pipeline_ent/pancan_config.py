"""Shared pan-cancer / E-NT feature-build conventions."""

from __future__ import annotations

# Include hematologic primaries so LAML (and similar) enter the 33-type cohort.
TUMOR_SAMPLE_TYPES = frozenset(
    {
        "Primary Tumor",
        "Primary Blood Derived Cancer - Peripheral Blood",
        "Primary Blood Derived Cancer - Bone Marrow",
    }
)

DEFAULT_PANCAN_OUTPUT = "data/ent_pancan33"
