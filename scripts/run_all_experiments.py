"""Run all Yukawa PINN experiments (alpha inversion, joint inversion, galaxy rotation)."""

from __future__ import annotations

import json
from pathlib import Path

from yukawa_pinn.cli import run_experiment_from_config
from yukawa_pinn.config import load_config


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    configs = [
        root / "configs" / "point_mass_alpha.yaml",
        root / "configs" / "joint_alpha_lambda.yaml",
        root / "configs" / "galaxy_rotation.yaml",
    ]

    summary: dict[str, dict] = {}
    for cfg_path in configs:
        cfg = load_config(cfg_path)
        cfg.output_dir = str(root / "outputs")
        print("=" * 82)
        metrics = run_experiment_from_config(cfg, save_artifacts=True, verbose=True)
        summary[cfg.name] = metrics

    summary_path = root / "outputs" / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=" * 82)
    print(f"All experiments complete. Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
