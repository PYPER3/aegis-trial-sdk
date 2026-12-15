# Add AEGIS to an existing training job

Use the [Trial installation](../README.md#install) and start with a supported
model. Install and pin the framework dependencies from your trial environment.
These examples assume a single process, no skipped optimizer steps and a fixed
number of monitored forwards per update.

## Hugging Face Trainer

Use your existing Trainer and set `gradient_accumulation_steps` to a count that
every update will actually consume. Use a loader with complete accumulation
windows even at the end of an epoch. Start with one forward per update if you
are unsure.

```python
from aegis import AegisMonitor
from aegis.integrations import AegisCallback

monitor = AegisMonitor(
    trainer.model,
    expected_microbatches=trainer.args.gradient_accumulation_steps,
    log_path="aegis-events.jsonl",
)
trainer.add_callback(AegisCallback(monitor))
trainer.train()
```

For a source checkout, install the optional dependencies with
`python -m pip install ".[transformers]"`. The adapter uses the starting
`global_step` as the event ID and includes the completion counter in
`metrics.trainer_step`. The callback does not receive a per-update loss.
It finalizes and optionally logs an event, but a fresh Trial Core 0.1.2 monitor
cannot confirm a detection without the loss history. Use an explicit training
loop that supplies the update loss to `end_step` when you need confirmed
detections. The callback returns Trainer control and does not expose the event
directly. Set `log_path` to inspect its state in the local JSONL log.
Disable automatic batch-size retries for monitored runs. After an interrupted
run, construct a fresh monitor with a new log path before resuming.

## TRL SFT and PEFT/LoRA

In your existing TRL job, construct the SFTTrainer with your normal
`peft_config` first. Then use exactly the same registration snippet above
with that trainer. For a plain PEFT loop, apply your LoRA configuration to the
model with `get_peft_model` before building the optimizer and monitor. For
both paths, check which modules the trial is configured to observe and verify
that supervision and model wrapping preserve the expected forward schedule.
Start without packing, quantization, or activation checkpointing unless covered
by your trial configuration.

## Accelerate

In a single-process job, with an already prepared model, optimizer and loader,
this example uses one forward per update. Keep the normal step and loss
calculation for your job.

```python
from aegis import AegisMonitor

# accelerator = Accelerator(gradient_accumulation_steps=1)
# model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
monitor = AegisMonitor(accelerator.unwrap_model(model), expected_microbatches=1)
for step, batch in enumerate(loader):
    with accelerator.accumulate(model):
        monitor.begin_step(step)
        optimizer.zero_grad()
        loss = model(**batch).loss
        accelerator.backward(loss)
        optimizer.step()
        event = monitor.end_step(loss=loss.detach())
```

For accumulation, use one begin per window, keep it open across its forwards
and end it at the actual update boundary after the optimizer call. Check
`accelerator.sync_gradients`, skipped updates, tail windows and the loss
aggregation against your trial configuration before enabling this path.

## PyTorch Lightning

For a LightningModule that already uses manual optimization
(`self.automatic_optimization = False`), add the following for the
single-device, one-optimizer, one-forward case.

```python
def on_train_start(self):
    from aegis import AegisMonitor

    self.aegis = AegisMonitor(self, expected_microbatches=1)

def training_step(self, batch, batch_idx):
    optimizer = self.optimizers()
    self.aegis.begin_step(self.global_step)
    optimizer.zero_grad()
    inputs, targets = batch
    loss = (self(inputs) - targets).square().mean()
    self.manual_backward(loss)
    optimizer.step()
    self.aegis.end_step(loss=loss.detach())
    return loss.detach()
```

Keep the job's existing loss and optimizer settings. This sketch assumes that
`self(inputs)` calls the monitored model. Lightning gradient accumulation,
multiple optimizers and automatic closures require different step boundaries.
