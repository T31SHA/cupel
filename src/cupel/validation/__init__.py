"""Walk-forward OOS, CPCV/PBO, DSR, and factor attribution validation (Phase 1)."""

from cupel.validation.cpcv import (
    CombinatorialPurgedCV,
    build_synthetic_ff5_mom_factors,
    compute_deflated_sharpe,
    compute_effective_trials,
    compute_ff5_mom_attribution,
    compute_pbo,
)
from cupel.validation.gates import (
    TrialLedger,
    evaluate_hard_gate_1,
    run_phase1_pipeline,
)
from cupel.validation.simulator import BacktestResult, run_panel_backtest

__all__ = [
    "BacktestResult",
    "CombinatorialPurgedCV",
    "TrialLedger",
    "build_synthetic_ff5_mom_factors",
    "compute_deflated_sharpe",
    "compute_effective_trials",
    "compute_ff5_mom_attribution",
    "compute_pbo",
    "evaluate_hard_gate_1",
    "run_panel_backtest",
    "run_phase1_pipeline",
]
