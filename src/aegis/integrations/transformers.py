"""Optional Hugging Face Trainer callback."""

from typing import Any

try:
    from transformers import TrainerCallback
except ModuleNotFoundError as exc:
    if exc.name != "transformers":
        raise

    class TrainerCallback:
        """Allow direct lifecycle use when Transformers is absent."""


class AegisCallback(TrainerCallback):
    """Observe a Trainer step without changing its control or supplying a loss.

    Trainer advances global_step between the two callbacks. The event uses the
    starting step ID and trainer_step records Trainer's completion counter.
    """

    def __init__(self, monitor: Any):
        self.monitor = monitor

    def on_step_begin(self, args, state, control, **kwargs):
        self.monitor.begin_step(state.global_step)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        self.monitor.end_step(metrics={"trainer_step": state.global_step})
        return control
