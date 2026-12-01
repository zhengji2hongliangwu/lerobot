#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Training run tracking with Trackio (https://huggingface.co/docs/trackio).

Runs live in a local SQLite database under ``~/.cache/huggingface/trackio`` and are viewed with
``trackio show --project <project>``. Setting ``--trackio.space_id`` syncs the run to a Hugging Face
Space instead, which is the only option that survives a remote job.

Set ``--trackio.backend=swanlab`` to log to SwanLab (https://swanlab.cn) instead. The SwanLab
backend accepts the same options and additionally reads ``SWANLAB_MODE`` (cloud/local/offline/
disabled), ``SWANLAB_WORKSPACE`` and ``SWANLAB_API_KEY`` from the environment.
"""

import inspect
import logging
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE
from termcolor import colored

from lerobot.configs.train import TrainPipelineConfig
from lerobot.utils.constants import PRETRAINED_MODEL_DIR
from lerobot.utils.import_utils import _trackio_available, require_package

if TYPE_CHECKING or _trackio_available:
    import trackio

TRACKIO_MODES = frozenset({"train", "eval"})
TRACKER_BACKENDS = frozenset({"trackio", "swanlab"})


def cfg_to_group(cfg: TrainPipelineConfig) -> str:
    """Return the Trackio group for a run, built from what the run trains on."""
    trainable_kind = "reward_model" if cfg.is_reward_model_training else "policy"
    parts = [f"{trainable_kind}:{cfg.trainable_config.type}", f"seed:{cfg.seed}"]
    if cfg.dataset is not None:
        parts.append(f"dataset:{cfg.dataset.repo_id}")
    if cfg.env is not None:
        parts.append(f"env:{cfg.env.type}")
    return "-".join(parts)


def get_safe_artifact_name(name: str) -> str:
    """Trackio addresses artifacts as ``project/name:alias``, so neither separator may appear in the name."""
    return name.replace(":", "_").replace("/", "_")


class TrackioLogger:
    """Logs training metrics, evaluation videos and checkpoints to Trackio or SwanLab."""

    def __init__(self, cfg: TrainPipelineConfig, backend: str | None = None) -> None:
        self.cfg = cfg.trackio
        self._group = cfg_to_group(cfg)
        self.backend = (backend or getattr(self.cfg, "backend", None) or "trackio").lower()
        if self.backend not in TRACKER_BACKENDS:
            raise ValueError(
                f"Unknown tracking backend {self.backend!r}, expected one of {sorted(TRACKER_BACKENDS)}."
            )
        if self.backend == "swanlab":
            self._init_swanlab(cfg)
            return

        require_package("trackio", "training")

        # Trackio resumes by run name. The name is generated once, persisted with the checkpoint's
        # train_config.json, and reused when the checkpoint is resumed. "allow" reattaches to that run when
        # the target store has it and otherwise starts a new run under the same name (another machine, a
        # fresh Space, a wiped cache), where "must" would crash.
        generated = self.cfg.run_name is None
        if generated:
            if cfg.resume and self.cfg.resume != "must":
                logging.warning(
                    "The resumed checkpoint has no Trackio run name, starting a new run. Pass "
                    "`--trackio.run_name=<previous run>` to reattach to an existing one."
                )
            self.cfg.run_name = f"{cfg.job_name}-{uuid.uuid4().hex[:8]}"
        resume = self.cfg.resume or ("allow" if cfg.resume and not generated else "never")
        self._run = trackio.init(
            project=self.cfg.project,
            name=self.cfg.run_name,
            group=self._group,
            space_id=self.cfg.space_id,
            private=self.cfg.private,
            config=cfg.to_dict(),
            resume=resume,
            capture_console=self.cfg.capture_console,
        )

        # `run.url` is the resolved Space id (`user/space`, also for a bare name or TRACKIO_SPACE_ID),
        # a self-hosted server URL, or None for the local database.
        remote = self._run.url
        logging.info(colored("Logs will be synced with Trackio.", "blue", attrs=["bold"]))
        if remote and remote.startswith(("http://", "https://")):
            where = remote
        elif remote:
            self.cfg.space_id = remote
            where = f"https://huggingface.co/spaces/{remote}"
        else:
            where = f'trackio show --project "{self.cfg.project}"'
        logging.info(f"Track this run --> {colored(where, 'yellow', attrs=['bold'])}")

    def _init_swanlab(self, cfg: TrainPipelineConfig) -> None:
        try:
            import swanlab
        except ImportError as exc:
            raise ImportError("SwanLab is not installed. Install it with `pip install swanlab`.") from exc
        self._swanlab = swanlab

        generated = self.cfg.run_name is None
        if generated:
            if cfg.resume and self.cfg.resume != "must":
                logging.warning(
                    "The resumed checkpoint has no SwanLab run name, starting a new run. Pass "
                    "`--trackio.run_name=<previous run>` to reattach to an existing one."
                )
            self.cfg.run_name = f"{cfg.job_name}-{uuid.uuid4().hex[:8]}"

        # SwanLab renamed these keyword arguments across releases (`experiment_name`/`logdir` in
        # 0.6.x, `name`/`log_dir` in 0.10+), so only pass what the installed version accepts.
        try:
            params = inspect.signature(swanlab.init).parameters
        except (TypeError, ValueError):
            params = {}

        logdir = str(Path(cfg.output_dir) / "swanlog")
        init_kwargs = {
            "project": self.cfg.project,
            "tags": [self._group],
            "config": cfg.to_dict(),
            "mode": os.environ.get("SWANLAB_MODE", "cloud"),
        }
        if "name" in params:
            init_kwargs["name"] = self.cfg.run_name
        elif "experiment_name" in params:
            init_kwargs["experiment_name"] = self.cfg.run_name
        else:
            init_kwargs["name"] = self.cfg.run_name
        if "log_dir" in params:
            init_kwargs["log_dir"] = logdir
        elif "logdir" in params:
            init_kwargs["logdir"] = logdir
        workspace = os.environ.get("SWANLAB_WORKSPACE")
        if workspace and "workspace" in params:
            init_kwargs["workspace"] = workspace
        # `SWANLAB_API_KEY` is read from the environment by both 0.6.x and 0.10.x.
        if cfg.resume and not generated:
            if "id" in params:
                init_kwargs["id"] = self.cfg.run_name
            if "resume" in params:
                init_kwargs["resume"] = "must"

        self._run = swanlab.init(**init_kwargs)

        logging.info(colored("Logs will be synced with SwanLab.", "blue", attrs=["bold"]))
        url = getattr(self._run, "url", None)
        if url:
            logging.info(f"Track this run --> {colored(url, 'yellow', attrs=['bold'])}")
        else:
            logging.info(
                "Track this run in the SwanLab dashboard --> "
                f"{colored(f'project={self.cfg.project} run={self.cfg.run_name}', 'yellow', attrs=['bold'])}"
            )

    def log_policy(self, checkpoint_dir: Path) -> None:
        """Uploads the policy weights of a checkpoint as a Trackio ``model`` artifact.

        The upload runs on the calling thread (a Space receives the file before this returns) and is
        best-effort: a failure is logged, never raised, so a flaky Space cannot kill a training run.
        """
        if self.cfg.disable_artifact:
            return
        if self.backend == "swanlab":
            logging.info(
                "SwanLab does not upload model artifacts; checkpoint stays on disk: %s", checkpoint_dir
            )
            return
        try:
            self._upload_policy_artifact(checkpoint_dir)
        except Exception as exc:  # noqa: BLE001
            logging.warning(f"Skipping Trackio model artifact upload for {checkpoint_dir}: {exc}")

    def _upload_policy_artifact(self, checkpoint_dir: Path) -> None:
        step_id = checkpoint_dir.name
        artifact_name = get_safe_artifact_name(f"{self._group}-{step_id}")
        artifact = trackio.Artifact(artifact_name, type="model")
        pretrained_model_dir = checkpoint_dir / PRETRAINED_MODEL_DIR

        # A PEFT checkpoint stores adapter files instead of model.safetensors.
        adapter_model_file = pretrained_model_dir / "adapter_model.safetensors"
        standard_model_file = pretrained_model_dir / SAFETENSORS_SINGLE_FILE

        if adapter_model_file.exists():
            artifact.add_file(adapter_model_file)
            adapter_config_file = pretrained_model_dir / "adapter_config.json"
            if adapter_config_file.exists():
                artifact.add_file(adapter_config_file)
            # The policy config is needed to load the adapter back.
            config_file = pretrained_model_dir / "config.json"
            if config_file.exists():
                artifact.add_file(config_file)
        elif standard_model_file.exists():
            artifact.add_file(standard_model_file)
        else:
            logging.warning(
                f"No {SAFETENSORS_SINGLE_FILE} or adapter_model.safetensors found in {pretrained_model_dir}. "
                "Skipping model artifact upload to Trackio."
            )
            return

        trackio.log_artifact(artifact)

    def log_dict(
        self, d: dict, step: int | None = None, mode: str = "train", custom_step_key: str | None = None
    ) -> None:
        """Logs scalar metrics under ``<mode>/<key>``.

        With ``step`` the metrics are placed on the run's step axis. With ``custom_step_key`` (asynchronous
        RL, where several clocks coexist) the metrics are logged on the tracker's auto-incremented step and
        the custom step is kept as a plain metric, to be selected as the x-axis in the dashboard.
        """
        if mode not in TRACKIO_MODES:
            raise ValueError(mode)
        if step is None and custom_step_key is None:
            raise ValueError("Either step or custom_step_key must be provided.")
        if custom_step_key is not None and custom_step_key not in d:
            raise ValueError(f"custom_step_key {custom_step_key!r} is missing from the logged metrics.")

        batch_data = {}
        for k, v in d.items():
            if not isinstance(v, (int | float | str)):
                logging.warning(
                    f'Trackio logging of key "{k}" was ignored as its type "{type(v)}" is not handled by this wrapper.'
                )
                continue
            batch_data[f"{mode}/{k}"] = v

        if not batch_data:
            return
        if self.backend == "swanlab":
            if custom_step_key is not None:
                self._swanlab.log(batch_data)
            else:
                self._swanlab.log(batch_data, step=step)
        elif custom_step_key is not None:
            trackio.log(batch_data)
        else:
            trackio.log(batch_data, step=step)

    def log_video(self, video_path: str, step: int, mode: str = "train") -> None:
        """Logs a video file under ``<mode>/video``."""
        if mode not in TRACKIO_MODES:
            raise ValueError(mode)
        if self.backend == "swanlab":
            video_cls = getattr(self._swanlab, "Video", None)
            if video_cls is None:
                logging.warning(f"SwanLab Video API is unavailable; skipping {video_path}")
                return
            try:
                self._swanlab.log({f"{mode}/video": video_cls(video_path)}, step=step)
            except Exception as exc:  # noqa: BLE001 - a video failure must not kill training
                logging.warning(f"Skipping SwanLab video upload for {video_path}: {exc}")
            return
        video = trackio.Video(video_path, caption=f"{mode} step {step}")
        trackio.log({f"{mode}/video": video}, step=step)

    def finish(self) -> None:
        """Flushes pending logs and closes the run."""
        if self.backend == "swanlab":
            self._swanlab.finish()
            return
        trackio.finish()
