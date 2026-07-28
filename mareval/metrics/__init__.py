"""Reference metrics (PSNR, SSIM, RMSE), LPIPS, and aggregation."""

from mareval.metrics.aggregate import (
    METRIC_ORDER,
    aggregate_by_group,
    compare_models,
    format_table,
    summarize_metric,
)
from mareval.metrics.image import calculate_psnr, calculate_rmse, calculate_ssim
from mareval.metrics.perceptual import LPIPSScorer

__all__ = [
    "calculate_psnr",
    "calculate_ssim",
    "calculate_rmse",
    "LPIPSScorer",
    "aggregate_by_group",
    "summarize_metric",
    "format_table",
    "compare_models",
    "METRIC_ORDER",
]
