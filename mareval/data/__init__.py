"""Dataset loaders for the two benchmarks.

Present again after the ``eval2`` branch lost this package to an unanchored
``data/`` line in ``.gitignore``.
"""

from mareval.data.clinic_metal import ClinicMetalDataset, hu_to_mu, metal_threshold_mu
from mareval.data.syn_deeplesion import (
    GROUP_OF_INDEX,
    METAL_GROUPS,
    SynDeepLesionDataset,
)
from mareval.data.verify import verify_clinic_metal, verify_syn_deeplesion

__all__ = [
    "SynDeepLesionDataset",
    "ClinicMetalDataset",
    "METAL_GROUPS",
    "GROUP_OF_INDEX",
    "hu_to_mu",
    "metal_threshold_mu",
    "verify_syn_deeplesion",
    "verify_clinic_metal",
]
