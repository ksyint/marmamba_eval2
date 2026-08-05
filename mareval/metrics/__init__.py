"""Reference metrics, perceptual metrics, CT-physics endpoints and statistics.

Five layers, in the order docs/metrics.md argues for them:

``image``      PSNR, SSIM, RMSE — vendored unchanged, the published protocol.
``perceptual`` LPIPS, and DISTS in ``deep``, both optional and torch-backed.
``fullref``    MS-SSIM, FSIM, VIFp, GMSD, HaarPSI — torch-free, chosen for
               their measured agreement with radiologist ratings.
``ct``         HU accuracy, artifact index, noise texture, edge preservation —
               the CT-side measurements that catch over-smoothing.
``spatial``    Metal-distance-conditioned error, local SSIM, streak index.
``stats``      Paired clustered bootstrap, FDR control, promotion gate.

Only the first layer is on by default; the rest are opt-in by family name so
that turning them on can add columns but never move the three the published
tables are built from.
"""

from mareval.metrics.aggregate import (
    HIGHER_IS_BETTER,
    METRIC_FAMILIES,
    METRIC_ORDER,
    aggregate_by_group,
    compare_models,
    format_table,
    resolve_metric_names,
    summarize_metric,
)
from mareval.metrics.ct import HUTransform, ct_metrics
from mareval.metrics.fullref import (
    calculate_fsim,
    calculate_gmsd,
    calculate_haarpsi,
    calculate_ms_ssim,
    calculate_vif,
    fullref_metrics,
)
from mareval.metrics.image import calculate_psnr, calculate_rmse, calculate_ssim
from mareval.metrics.perceptual import LPIPSScorer
from mareval.metrics.spatial import spatial_metrics
from mareval.metrics.stats import (
    bootstrap_ci,
    compare_endpoints,
    format_hardening_table,
    paired_differences,
    promotion_gate,
)

__all__ = [
    # core
    "calculate_psnr",
    "calculate_ssim",
    "calculate_rmse",
    # perceptual
    "LPIPSScorer",
    # full-reference
    "calculate_ms_ssim",
    "calculate_fsim",
    "calculate_vif",
    "calculate_gmsd",
    "calculate_haarpsi",
    "fullref_metrics",
    # CT physics
    "HUTransform",
    "ct_metrics",
    # spatial
    "spatial_metrics",
    # statistics
    "paired_differences",
    "bootstrap_ci",
    "compare_endpoints",
    "promotion_gate",
    "format_hardening_table",
    # aggregation
    "aggregate_by_group",
    "summarize_metric",
    "format_table",
    "compare_models",
    "resolve_metric_names",
    "METRIC_ORDER",
    "METRIC_FAMILIES",
    "HIGHER_IS_BETTER",
    "DISTSScorer",
]


def __getattr__(name):
    """Expose DISTSScorer without importing it eagerly.

    ``mareval.metrics.deep`` only touches torch inside its methods, but keeping
    it out of the module-level imports makes the torch-free guarantee obvious
    rather than incidental.
    """
    if name == "DISTSScorer":
        from mareval.metrics.deep import DISTSScorer

        return DISTSScorer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
