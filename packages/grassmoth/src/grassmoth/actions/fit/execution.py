"""posterior: Bayesian inference and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp

from grassmoth.artifacts.base import Value
from grassmoth.models.ssm import compiled_access as numeric
from grassmoth.models.ssm.compile.observation_windows import compile_observation_scan
from grassmoth.models.ssm.inference.types import UnretainedRun
from grassmoth.models.ssm.inference.warmup.outcomes import InitializationFailure
from grassmoth.models.ssm.preparation.panel import PreparedFit, prepare_fit
from grassmoth.models.ssm.preparation.preflight import ObservationPreflightFailure

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from grassmoth.actions.contracts.io import FitInputs
    from grassmoth.artifacts.continuation import SamplerCheckpoint
    from grassmoth.compute.context import ModelExecutionContext
    from grassmoth.models.ssm.inference.types import MCMCPosterior
    from grassmoth.models.ssm.preparation.binding import BoundPanel


@dataclass(frozen=True)
class FittedModelResult:
    """Successful production inference, including its aligned runtime inputs."""

    duration_seconds: float
    result: MCMCPosterior | UnretainedRun
    panel: BoundPanel

    @classmethod
    def from_run(
        cls, duration_seconds: float, result: MCMCPosterior | UnretainedRun, panel: BoundPanel
    ) -> FittedModelResult:
        """Bind a successful producer's retained buffers and observations."""
        return cls(duration_seconds, result, panel)


class ModelFitFailure(Value):
    """Unavailable inference with no posterior to persist."""

    error: str
    duration_seconds: float


def _fit_elapsed_seconds(start: float, clock: Callable[[], float]) -> float:
    return clock() - start


def _format_name_preview(names: Sequence[str], limit: int = 4) -> str:
    if not names:
        return "none"
    preview = ", ".join(names[:limit])
    if len(names) > limit:
        preview = f"{preview}, ..."
    return preview


def _observed_cell_counts(observations: jnp.ndarray) -> tuple[int, int]:
    total_cells = int(observations.size)
    observed_cells = int(jnp.sum(~jnp.isnan(observations)).item())
    return observed_cells, total_cells


def _time_span_days(times: jnp.ndarray) -> float:
    if times.size <= 1:
        return 0.0
    return float((times[-1] - times[0]).item())


def _support_summary(panel: BoundPanel) -> str:
    support = panel.observation_support
    if not support.requires_interval_summary_handling:
        return "point-only"
    return (
        f"interval({len(support.interval_summary_manifest_names)}: "
        f"{_format_name_preview(support.interval_summary_manifest_names)}) "
        f"max_active_windows={compile_observation_scan(support.window_plan).max_active_windows}"
    )


def fit_model(
    inputs: FitInputs,
    *,
    continuation: SamplerCheckpoint | None,
    execution_context: ModelExecutionContext,
) -> FittedModelResult | ModelFitFailure:
    """Fit the selected SSM using supplied computation, timing and logging dependencies."""
    clock = execution_context.clock
    logger = execution_context.logger
    data_for_model, sampler = inputs.data_for_model, inputs.sampler
    if (failure := sampler.support_failure) is not None:
        return ModelFitFailure(error=failure.message, duration_seconds=0.0)
    logger.info(
        "Fitting model: rows=%d indicators=%d sampler=%s",
        sum(series.history.times.layout[0][0] for series in data_for_model.series.values()),
        len(data_for_model.series),
        sampler.algorithm.method,
    )
    t0 = clock()

    from grassmoth.models.ssm.compile.inputs import compile_ssm_inputs_from_model

    compiled = compile_ssm_inputs_from_model(inputs.selection)
    prep_t0 = clock()
    prepared = prepare_fit(compiled, data_for_model, compiler=execution_context.compiler)
    if not isinstance(prepared, PreparedFit):
        return ModelFitFailure(
            error=prepared.message, duration_seconds=_fit_elapsed_seconds(t0, clock)
        )
    panel = prepared.panel
    observed_cells, total_cells = _observed_cell_counts(panel.observations)
    logger.info(
        "Prepared runtime in %.1fs: wide_rows=%d timepoints=%d manifest_vars=%d "
        "observed_cells=%d/%d time_span_days=%.2f support=%s",
        _fit_elapsed_seconds(prep_t0, clock),
        len(panel.times),
        len(panel.times),
        len(numeric.observation_names(panel.compiled_dynamical_model)),
        observed_cells,
        total_cells,
        _time_span_days(panel.times),
        _support_summary(panel),
    )
    logger.info(
        "Manifest order: %s",
        _format_name_preview(numeric.observation_names(panel.compiled_dynamical_model), limit=6),
    )

    # Fit the model and retain the exact joint posterior.
    logger.info("Starting inference kernel...")
    fit_t0 = clock()
    from grassmoth.models.ssm.inference.fit import run_inference_fit

    result = run_inference_fit(
        prepared.inputs.prior_runtime_bundle,
        prepared.panel,
        sampler=sampler,
        execution_context=execution_context,
        continuation=continuation,
    )
    if isinstance(result, (ObservationPreflightFailure, InitializationFailure)):
        return ModelFitFailure(
            error=result.message, duration_seconds=_fit_elapsed_seconds(t0, clock)
        )
    logger.info(
        "Inference complete in %.1fs: wide_rows=%d manifest_vars=%d",
        _fit_elapsed_seconds(fit_t0, clock),
        len(panel.times),
        len(numeric.observation_names(panel.compiled_dynamical_model)),
    )

    logger.info(
        "Retaining native posterior and sampler telemetry: n_samples=%d",
        0
        if isinstance(result, UnretainedRun)
        else result.diagnostics.mcmc.num_chains * result.diagnostics.mcmc.num_samples,
    )
    return FittedModelResult(
        duration_seconds=_fit_elapsed_seconds(t0, clock), result=result, panel=panel
    )
