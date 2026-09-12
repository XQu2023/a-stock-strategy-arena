"""DUJI Daily Pipeline V1. Orchestrates existing FE / PERF / Publisher / website stages."""

from app.research.duji_daily_pipeline.pipeline_v1 import PIPELINE_VERSION, run_pipeline_v1

__all__ = ["PIPELINE_VERSION", "run_pipeline_v1"]
