"""Main entry point for the meds_eval package."""
import json
import logging
import os
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import hydra
import polars as pl
from omegaconf import DictConfig, OmegaConf

from meds_eval.bootstrap import DEFAULT_KEY
from meds_eval.evaluate import DEFAULT_MIN_SUBJECTS_PER_DRAW, DRAWABLE_METRICS, evaluate_binary_classification
from meds_eval.subgroups import DEFAULT_MIN_CELL_SIZE, DEFAULT_MIN_OUTCOME_CELL_SIZE

config_yaml = files("meds_eval").joinpath("configs/meds_eval.yaml")

logger = logging.getLogger(__name__)


def _bootstrap_key(bootstrap_cfg) -> str:
    """The resampling key: from the environment variable named by `key_env` if set, else `key`.

    A secret key must come from the environment: the configuration, `key` included, is logged.
    """
    if env := bootstrap_cfg.get("key_env"):
        if env not in os.environ:
            raise ValueError(f"bootstrap.key_env names {env}, which is not set.")
        return os.environ[env]
    return str(bootstrap_cfg.get("key", DEFAULT_KEY))


@hydra.main(version_base=None, config_path=str(config_yaml.parent.resolve()), config_name=config_yaml.stem)
def main(cfg: DictConfig) -> None:
    st = datetime.now()
    logger.info(f"Starting evaluation with config:\n{OmegaConf.to_yaml(cfg)}")

    # Load the model prediction dataframe
    logger.info(f"Loading model predictions dataframe '{cfg.predictions_path}'")
    predictions = pl.read_parquet(cfg.predictions_path)

    # Set output path
    evaluation_output_file = Path(cfg.output_file)
    evaluation_output_file.parent.mkdir(exist_ok=True, parents=True)

    # Optional settings; defaults keep the output of older configs unchanged.
    bootstrap_cfg = cfg.get("bootstrap") or {}
    draws_cfg = bootstrap_cfg.get("draws") or {}
    subgroups_cfg = cfg.get("subgroups") or {}
    groups = None
    if cfg.get("groups_path"):
        logger.info(f"Loading subgroup attributes '{cfg.groups_path}'")
        groups = pl.read_parquet(cfg.groups_path)

    # Run the evaluation
    logger.info("Running evaluation...")
    result = evaluate_binary_classification(
        predictions,
        samples_per_subject=cfg.samples_per_subject,
        resampling_seed=cfg.resampling_seed,
        bootstrap_n_resamples=int(bootstrap_cfg.get("n_resamples", 0)),
        bootstrap_key=_bootstrap_key(bootstrap_cfg),
        bootstrap_level=float(bootstrap_cfg.get("level", 0.95)),
        bootstrap_n_draws=int(draws_cfg.get("n", 0)),
        bootstrap_draw_levels=tuple(draws_cfg.get("levels", ("subject",))),
        bootstrap_draw_metrics=tuple(draws_cfg.get("metrics", DRAWABLE_METRICS)),
        min_subjects_per_draw=int(draws_cfg.get("min_subjects_per_draw", DEFAULT_MIN_SUBJECTS_PER_DRAW)),
        groups=groups,
        min_cell_size=int(subgroups_cfg.get("min_cell_size", DEFAULT_MIN_CELL_SIZE)),
        min_outcome_cell_size=int(subgroups_cfg.get("min_outcome_cell_size", DEFAULT_MIN_OUTCOME_CELL_SIZE)),
    )

    # Save the results
    with open(evaluation_output_file, "w") as f:
        json.dump(result, f, indent=4)

    logger.info(f"Completed in {datetime.now() - st}. Results saved to '" f"{evaluation_output_file}'.")


if __name__ == "__main__":
    main()
