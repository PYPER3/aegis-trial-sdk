# AEGIS Trial SDK

AEGIS aims to flag potential training instability by observing how a model's
internal activations change across training updates. When the qualified
detector identifies an unusual pattern, you can record the event alongside
loss and other metrics. For example, you can inspect the loss and gradient
trends around a flagged update to investigate what happened during the run.

The Trial SDK connects your training loop to a separately supplied AEGIS Trial
Core. The Trial runs locally and returns a detection event for each monitored
update. Your training code remains in control of the optimizer, learning rate,
checkpoints and any response to an event. A detection is a signal for review.
It does not establish the cause of an anomaly or guarantee that training will
fail.

## How it works

1. Attach an `AegisMonitor` to the model you train.
2. Begin observation before the training forwards for an optimizer update.
3. Run your usual backward pass and optimizer step.
4. End observation to receive an `AegisEvent` and optionally log it locally.

When using gradient accumulation, set `expected_microbatches` to the number of
training forwards per optimizer update. The monitor raises an error if the
capture count differs. The Core combines the configured observations for the
update before producing the event.

## Platform and framework support

The public SDK can be installed with CPython 3.11, 3.12 or 3.13. Live detection
in the initial Trial requires the separately supplied, qualified Linux x86_64
Core wheel for CPython 3.11. Installing the SDK alone does not enable detection.
Use the Core hash and configuration supplied with your trial materials.

The SDK includes a PyTorch loop interface, a Hugging Face Trainer callback and
a helper for gathering rank-local events. The [framework compatibility
matrix](supported-platforms.md) and [integration examples](examples/frameworks.md)
describe the supported integration paths and the checks needed for each
training configuration. Model, precision, accumulation and distributed settings
can affect what the detector observes.

## Install

In your Linux CPython 3.11 environment, verify the separately supplied Core
wheel against the SHA-256 value in your trial delivery before installing it.

```bash
echo "<supplied-sha256>  aegis_trial_core-0.1.2-cp311-cp311-linux_x86_64.whl" | sha256sum --check -
python3.11 -m pip install /path/to/aegis_trial_core-0.1.2-cp311-cp311-linux_x86_64.whl
python3.11 -m pip install aegis-trial-sdk
```

For a source checkout, replace the SDK install command with
`python3.11 -m pip install .`. The public SDK does not bundle or install the
Core. Constructing `AegisMonitor` without a compatible Core raises a local error.

## Monitor a training update

This example assumes one forward per optimizer update. Keep your existing
training loss, optimizer and scheduling logic. See
[the PyTorch example](examples/pytorch_training_loop.py) for a complete loop.

```python
from aegis import AegisMonitor

monitor = AegisMonitor(model, expected_microbatches=1, log_path="aegis-events.jsonl")

for step, batch in enumerate(loader):
    monitor.begin_step(step)
    optimizer.zero_grad()
    loss = model(batch).sum()
    loss.backward()
    optimizer.step()
    event = monitor.end_step(loss=loss.detach())
    if event.detected:
        print(event.step, event.anomaly_state, event.detection_confidence)
```

An `AegisEvent` contains the step, `anomaly_state`,
`detection_confidence` and `recommended_next_step`. Use `event.detected` to
check whether the detector marked that update. Confidence may be `None`.
The recommendation is informational and does not execute an intervention.

For Hugging Face Trainer, register `aegis.integrations.AegisCallback` with
your monitor. The callback does not receive per-update loss. For DDP,
`aegis.integrations.gather_events` collects each worker's event on rank zero.
See the [framework examples](examples/frameworks.md) and
[DDP example](examples/ddp_integration.py) for step boundaries and limitations.

## Privacy and release integrity

The SDK runs in the training process and makes no network connections. It can
write events to a local path you choose. See [DATA_FLOW.md](DATA_FLOW.md) and
[PRIVACY.md](PRIVACY.md).

`aegis-demo --preview` produces a simulated report preview. It does not run the
live detector.

Verify published SDK artifacts with `sha256sum --check SHA256SUMS` when the
release includes that file. The Core has its own delivery manifest and hash.
Use the authorized Core supplied with your trial materials.
