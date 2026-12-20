"""Project Cupel command-line interface built with Typer and Rich."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from cupel.api.service import CupelPortalService
from cupel.config import CupelSettings
from cupel.data.pit_store import PITStore
from cupel.data.quality import run_pit_qa
from cupel.data.synthetic import generate_synthetic_pit_lake

app = typer.Typer(
    name="cupel",
    help="Project Cupel: PIT data lake, Hard Gate QA, status, and B2B API portal CLI.",
    no_args_is_help=True,
)
console = Console()


def _resolve_settings(
    data_dir: Path | None = None,
    artifacts_dir: Path | None = None,
) -> CupelSettings:
    base = CupelSettings()
    updates: dict[str, Path] = {}
    if data_dir is not None:
        updates["data_dir"] = data_dir
    if artifacts_dir is not None:
        updates["artifacts_dir"] = artifacts_dir
    return base.model_copy(update=updates) if updates else base


@app.command("init-synthetic")
def init_synthetic(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Target PIT Parquet data directory."),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed.")] = 42,
    n_equities: Annotated[
        int,
        typer.Option("--n-equities", min=10, help="Number of synthetic US equities."),
    ] = 60,
    start_year: Annotated[
        int,
        typer.Option("--start-year", help="First calendar year of the synthetic PIT lake."),
    ] = 2013,
    end_year: Annotated[
        int,
        typer.Option("--end-year", help="Final calendar year of the synthetic PIT lake."),
    ] = 2025,
) -> None:
    """Generate the deterministic 12-year synthetic bitemporal PIT Parquet lake."""
    settings = _resolve_settings(data_dir=data_dir)
    store = generate_synthetic_pit_lake(
        settings.data_dir,
        seed=seed,
        n_equities=n_equities,
        start_year=start_year,
        end_year=end_year,
    )
    manifest = store.load_manifest()

    table = Table(title=f"Cupel Synthetic PIT Lake ({settings.data_dir})")
    table.add_column("Table", style="cyan")
    table.add_column("Rows", justify="right", style="green")
    table.add_column("SHA-256 (prefix)", style="magenta")
    for name, entry in sorted(manifest.tables.items()):
        table.add_row(name, f"{entry.row_count:,}", entry.sha256[:12])
    console.print(table)


@app.command("pit-audit")
def pit_audit(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="PIT Parquet data directory to audit."),
    ] = None,
) -> None:
    """Run Pandera bitemporal QA and SHA-256 manifest verification; exit non-zero on failure."""
    settings = _resolve_settings(data_dir=data_dir)
    store = PITStore(settings.data_dir)
    manifest_res = store.verify_manifests()
    qa_res = run_pit_qa(store)
    passed = manifest_res.passed and qa_res.passed

    table = Table(title=f"Cupel Hard Gate 0 PIT Audit ({settings.data_dir})")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Details")
    table.add_row(
        "SHA-256 Manifests",
        "[green]PASS[/green]" if manifest_res.passed else "[red]FAIL[/red]",
        manifest_res.details,
    )
    table.add_row(
        "Pandera Bitemporal QA",
        "[green]PASS[/green]" if qa_res.passed else "[red]FAIL[/red]",
        qa_res.details,
    )
    console.print(table)

    if not passed:
        raise typer.Exit(code=1)


@app.command("status")
def status_cmd(
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="PIT Parquet data directory."),
    ] = None,
    artifacts_dir: Annotated[
        Path | None,
        typer.Option("--artifacts-dir", help="Artifacts directory."),
    ] = None,
) -> None:
    """Display Rich summary tables of PIT tables, manifests, artifacts, and kill-switch state."""
    settings = _resolve_settings(data_dir=data_dir, artifacts_dir=artifacts_dir)
    service = CupelPortalService(settings=settings)
    manifest = service.store.load_manifest()
    manifest_res = service.store.verify_manifests()
    ks = service.get_kill_switch_state()

    pit_table = Table(title=f"Cupel PIT Data Lake ({settings.data_dir})")
    pit_table.add_column("Table", style="cyan")
    pit_table.add_column("Rows", justify="right")
    pit_table.add_column("SHA-256")
    if manifest.tables:
        for name, entry in sorted(manifest.tables.items()):
            pit_table.add_row(name, f"{entry.row_count:,}", entry.sha256[:12])
    else:
        pit_table.add_row("(empty)", "0", "-")
    console.print(pit_table)

    artifact_files = (
        sorted(p.name for p in settings.artifacts_dir.iterdir() if p.is_file())
        if settings.artifacts_dir.exists()
        else []
    )
    ops_table = Table(title="Cupel Platform Status")
    ops_table.add_column("Subsystem", style="cyan")
    ops_table.add_column("State")
    ops_table.add_column("Details")
    ops_table.add_row(
        "Manifest Integrity",
        "[green]VALID[/green]" if manifest_res.passed else "[yellow]INVALID[/yellow]",
        manifest_res.details,
    )
    ops_table.add_row(
        "Kill-Switch",
        "[red]ACTIVE[/red]" if ks.active else "[green]CLEAR[/green]",
        f"level={ks.level} nav=${ks.nav_usd:,.2f} dd={ks.drawdown:.2%} reason={ks.reason or '-'}",
    )
    ops_table.add_row(
        "Artifacts",
        str(len(artifact_files)),
        ", ".join(artifact_files) if artifact_files else f"none in {settings.artifacts_dir}",
    )
    console.print(ops_table)


@app.command("serve-api")
def serve_api(
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "0.0.0.0",
    port: Annotated[
        int | None,
        typer.Option("--port", help="Bind TCP port (defaults to $PORT or 8000)."),
    ] = None,
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload.")] = False,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Override CUPEL_DATA_DIR for the API server."),
    ] = None,
    artifacts_dir: Annotated[
        Path | None,
        typer.Option("--artifacts-dir", help="Override CUPEL_ARTIFACTS_DIR for the API server."),
    ] = None,
) -> None:
    """Launch the Uvicorn ASGI server serving cupel.api.app:create_app."""
    if data_dir is not None:
        os.environ["CUPEL_DATA_DIR"] = str(data_dir)
    if artifacts_dir is not None:
        os.environ["CUPEL_ARTIFACTS_DIR"] = str(artifacts_dir)
    resolved_port = port if port is not None else int(os.getenv("PORT", "8000"))
    uvicorn.run(
        "cupel.api.app:create_app",
        host=host,
        port=resolved_port,
        reload=reload,
        factory=True,
    )


if __name__ == "__main__":
    app()
