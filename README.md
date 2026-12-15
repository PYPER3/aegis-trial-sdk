# AEGIS Trial SDK

AEGIS monitors model training for patterns of activation instability. It reports
when the detector identifies an unusual pattern, so you can review the event
alongside the loss and other metrics from your training run.

The Trial SDK connects your PyTorch training loop to a separately supplied
AEGIS Trial Core. Monitoring runs locally and returns an event for each
monitored optimizer update. The Trial is detection-only. Your code controls the
optimizer, learning rate, checkpoints and any response to an event. AEGIS can
also be licensed with a user-controlled intervention policy for closed-loop
operation.

A detection is a signal for review. It does not establish the cause of an
anomaly or guarantee that training will fail.

## How it works

1. Attach an `AegisMonitor` to the model you train.
2. Call `begin_step` once before the first training forward for an optimizer update.
3. Run all forward and backward passes for that update, then your optimizer step.
4. Call `end_step` once to receive an `AegisEvent` and optionally log it locally.

With gradient accumulation, keep the same observation open across the entire
accumulation window. Set `expected_microbatches` to the number of training
forwards per optimizer update. The monitor raises an error if the capture count
differs. The Core combines the observations for the update before producing the
event. Pass a scalar loss representing the whole update to `end_step`, such as
the mean of the microbatch losses or the token-weighted mean if their sizes
differ. Use the same loss definition throughout the run.

## Platform and framework support

**Live detection in the initial Trial requires Linux x86_64 and CPython 3.11**
with the separately supplied qualified Core wheel. The public SDK can also be
installed with CPython 3.12 or 3.13. Installing the SDK alone does not enable
live detection on those versions.

Qualified means the Core release was evaluated for the trial configuration
identified in the delivery materials. Verify the wheel against its supplied
SHA-256 and release receipt before installation. The Core
contains the detector settings, so there is no configuration file or hash
argument to pass to `AegisMonitor`. Set `expected_microbatches` to match your
training loop and use the model, precision and runtime specified in the trial
materials.

The SDK includes a PyTorch loop interface, a Hugging Face Trainer callback and
a helper for gathering rank-local events. The [framework compatibility
matrix](supported-platforms.md) and [integration examples](examples/frameworks.md)
describe the supported integration paths and the checks needed for each
training configuration. Model, precision, accumulation and distributed settings
can affect what the detector observes.

## Install

The public SDK supports CPython 3.11, 3.12 and 3.13. Live monitoring
currently requires Linux x86_64, CPython 3.11 and the separately supplied
qualified Core wheel.

To run a live Trial, use the commands below in your training environment.
Replace the wheel path and SHA-256 with the values from your trial delivery.
The checksum must match before the Core is installed.

```bash
(
  set -eu
  CORE_WHEEL="/path/to/aegis_trial_core-0.1.2-cp311-cp311-linux_x86_64.whl"
  CORE_SHA256="replace-with-supplied-sha256"
  printf '%s  %s\n' "$CORE_SHA256" "$CORE_WHEEL" | sha256sum --check -
  python3.11 -m pip install "$CORE_WHEEL"
  python3.11 -m pip install aegis-trial-sdk
)
```

For SDK-only installation, use `python -m pip install aegis-trial-sdk` with
a supported Python version. For a source checkout, run `python -m pip install .`
from the SDK repository. The public SDK does not bundle or install the Core.
Constructing `AegisMonitor` without a compatible Core raises a local error.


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
your monitor. The callback finalizes an event and can log its state through
`log_path`, but it does not supply per-update loss. A fresh Trial Core 0.1.2
monitor using this callback alone cannot build the loss history needed to
confirm a detection, so `detected` remains false. For live confirmation, use
an explicit training loop that passes the update loss to `end_step`.
For DDP,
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
