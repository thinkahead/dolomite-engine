# **************************************************
# Copyright (c) 2026, Mayank Mishra
# **************************************************

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Iterable

import torch
from torch.distributed.tensor import DTensor

from ...accelerator import Accelerator
from ..parallel import ProcessGroupManager
from ..utils import is_clearml_available, is_wandb_available
from .metrics_tracking import MetricsTrackingDict


if TYPE_CHECKING:
    from ..arguments import BaseArgs


if is_wandb_available():
    import wandb

if is_clearml_available():
    from clearml import Task


def is_tracking_rank() -> bool:
    return (
        ProcessGroupManager.get_data_parallel_rank() == 0
        and ProcessGroupManager.get_context_parallel_rank() == 0
        and ProcessGroupManager.is_tensor_parallel_first_rank()
        and ProcessGroupManager.get_pipeline_parallel_rank()
        == ProcessGroupManager.get_pipeline_parallel_world_size() - 1
    )


# track the Slurm job in W&B per run
_JOB_ID = os.getenv("SLURM_JOB_ID")


class ExperimentsTracker:
    """experiments tracker for training (wandb and/or clearml)"""

    def __init__(
        self,
        wandb_args: BaseArgs | None,
        checkpoint_metadata: dict,
        clearml_args: BaseArgs | None = None,
    ) -> ExperimentsTracker:
        self.is_tracking_rank = is_tracking_rank()
        self.wandb_enabled = wandb_args is not None
        self.clearml_enabled = clearml_args is not None
        self.tracking_enabled = self.wandb_enabled or self.clearml_enabled
        self.clearml_task = None

        if not self.is_tracking_rank or not self.tracking_enabled:
            return

        if self.wandb_enabled:
            kwargs = wandb_args.to_dict() if checkpoint_metadata is None else checkpoint_metadata
            resume = None if checkpoint_metadata is None else "auto"

            wandb.init(resume=resume, **kwargs)

            # this is for a custom step, we can't use the wandb step
            # since it doesn't allow time travel to the past
            wandb.define_metric("iteration", hidden=True)
            if _JOB_ID is not None:
                wandb.define_metric("job_id", step_metric="iteration", step_sync=True)

            wandb.define_metric("train/*", step_metric="iteration", step_sync=True)
            wandb.define_metric("val/*", step_metric="iteration", step_sync=True)
            wandb.define_metric("zpd_lp/*", step_metric="iteration", step_sync=True)

        if self.clearml_enabled:
            # Task.init reads CLEARML_API_ACCESS_KEY / _SECRET_KEY / _HOST from the env.
            # auto_connect_frameworks is off: scalars are reported explicitly from track().
            kwargs = clearml_args.to_dict()
            self.clearml_task = Task.init(
                project_name=kwargs.get("project"),
                task_name=kwargs.get("name"),
                tags=kwargs.get("tags"),
                continue_last_task=bool(checkpoint_metadata),
                auto_connect_frameworks=False,
                output_uri=False,
            )

    def log_args(self, args: BaseArgs, **extra_metadata) -> None:
        """log args

        Args:
            args (BaseArgs): pydantic object
        """

        if not self.is_tracking_rank:
            return

        if self.tracking_enabled:
            args: dict = args.to_dict()

            for k, v in extra_metadata.items():
                if k in args:
                    raise ValueError(f"duplicate key ({k})")
                args[k] = v

            if self.wandb_enabled:
                wandb.config.update(args, allow_val_change=True)
            if self.clearml_enabled:
                self.clearml_task.connect(args, name="args")

    def track(self, values: dict, step: int | None = None, context: str | None = None) -> None:
        """main tracking method

        Args:
            value (Any): value of the object to track
            step (int, optional): current step, auto-incremented if None. Defaults to None.
            context (str, optional): context for tracking. Defaults to None.
        """

        if not self.tracking_enabled:
            return

        if context is not None:
            values = {f"{context}/{k}": v for k, v in values.items()}

        # this is for a custom step, we can't use the wandb step
        # since it doesn't allow time travel to the past
        values["iteration"] = step
        if _JOB_ID is not None:
            values["job_id"] = _JOB_ID

        # FIXME this is needed to prevent TPU from getting stuck
        # on GPU, only 1 rank needs to call this but on TPUs, every rank needs to call this
        if Accelerator.get_accelerator() == Accelerator.tpu:
            values = {k: v.to("cpu") if isinstance(v, torch.Tensor) else v for k, v in values.items()}

        if self.is_tracking_rank:
            if self.wandb_enabled:
                wandb.log(values)
            if self.clearml_enabled:
                clearml_logger = self.clearml_task.get_logger()
                for key, value in values.items():
                    if key in ("iteration", "job_id"):
                        continue
                    title, _, series = key.partition("/")
                    if series == "":
                        series = title
                    try:
                        clearml_logger.report_scalar(
                            title=title,
                            series=series,
                            value=float(value),
                            iteration=step if step is not None else 0,
                        )
                    except (TypeError, ValueError):
                        pass

    def finish(self) -> None:
        if self.tracking_enabled and self.is_tracking_rank:
            if self.wandb_enabled:
                wandb.finish()
            if self.clearml_enabled:
                self.clearml_task.close()

    def state_dict(self) -> dict:
        if not self.is_tracking_rank:
            return

        state_dict = {}
        if self.wandb_enabled:
            state_dict = {
                "id": wandb.run.id,
                "name": wandb.run.name,
                "tags": wandb.run.tags,
                "group": wandb.run.group,
                "notes": wandb.run.notes,
                "entity": wandb.run.entity,
                "project": wandb.run.project,
            }

        return state_dict


def _maybe_gather_norm(tensor: torch.Tensor) -> float:
    norm = tensor.norm()
    if isinstance(norm, DTensor):
        norm = norm.full_tensor()
    return norm


@torch.no_grad()
def get_statistics_from_tensors(tensors: Iterable[tuple[str, torch.Tensor]], prefix: str) -> MetricsTrackingDict:
    total_norm = 0
    metrics_tracker = MetricsTrackingDict({})

    for name, tensor in tensors:
        norm = 0 if tensor is None else _maybe_gather_norm(tensor)
        metrics_tracker[f"{prefix}-norm/{name}"] = norm
        total_norm += norm**2

    metrics_tracker[f"{prefix}-norm/total"] = total_norm**0.5

    return metrics_tracker
