# Trial compatibility

## Install for live monitoring

Use Linux x86_64 and CPython 3.11 with the Core wheel and SHA-256 supplied
in your trial delivery. Follow the [installation steps](README.md#install).
Use the model, precision, accumulation settings and runtime versions in your
trial materials.

The public SDK can be installed on Python 3.11, 3.12 and 3.13. Installing the SDK
on a new Python version or native Windows does not make live monitoring available
there. A compatible and authorized Core wheel is required.

## Framework compatibility

| Framework | Integration effort | Customer path and evidence |
| --- | --- | --- |
| PyTorch, one process | Existing SDK lifecycle | Use the [PyTorch example](examples/pytorch_training_loop.py). Live qualification applies to the configuration in your trial materials. |
| Hugging Face Trainer | SDK callback | Register [the callback](examples/frameworks.md#hugging-face-trainer) on ordinary single-process training with fixed accumulation windows. The callback sends the Trainer completion counter and no per-step loss. |
| TRL | Reuse the callback for ordinary SFT | [Attach after constructing SFTTrainer](examples/frameworks.md#trl-sft-and-peftlora). Validate the forward count with your collator and settings. Preference, rollout and generation trainers can call the model more than once per training batch and need their own telemetry mapping. |
| PEFT/LoRA | Attach to the final model | [Create or inject the adapter first](examples/frameworks.md#trl-sft-and-peftlora). Adapter targets and frozen weights can change the inputs Core observes. Confirm model support and check detection behavior for that recipe. |
| Accelerate | Small training loop integration | Use the [explicit loop](examples/frameworks.md#accelerate). Start with a single device and fixed accumulation. Distributed strategies inherit the requirements of the backend. |
| PyTorch DDP | Existing rank-local event helper | [Gather events](examples/ddp_integration.py) after all ranks finalize the same step. This collects independent events on rank zero and does not compute a global detector decision. Validate rank-local telemetry for your topology. |
| DeepSpeed | Backend-specific integration | ZeRO 0/1 need an engine-specific step adapter and parity checks. ZeRO 2/3, offload and pipeline execution can change signals visible on each rank and require a reviewed telemetry design before deployment. |
| PyTorch FSDP | Substantial integration | Sharding and rematerialization affect what the observer can see and when. A sharding-aware capture and aggregation design is required for live support. |
| PyTorch Lightning | Small adapter for explicit manual optimization | [Bracket the update in training_step](examples/frameworks.md#pytorch-lightning) on one device. Automatic optimization requires a strategy-aware adapter that can delimit the forwards belonging to an update. |

Framework references include [Trainer callbacks](https://huggingface.co/docs/transformers/trainer_callbacks),
[TRL SFT](https://huggingface.co/docs/trl/sft_trainer), [PEFT LoRA](https://huggingface.co/docs/peft/main/en/package_reference/lora),
[Accelerate accumulation](https://huggingface.co/docs/accelerate/main/concept_guides/gradient_synchronization),
[DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html),
[PyTorch FSDP](https://docs.pytorch.org/docs/stable/fsdp.html) and
[Lightning optimization](https://lightning.ai/docs/pytorch/stable/common/optimization.html).

## When detection qualification needs review

An integration test can confirm that the correct forwards are grouped into one
event per step and that training control is preserved. Compare capture counts,
observed layers, ordering, ranks, precision and loss inputs with the configuration
in the trial materials before treating a new integration as equivalent.
Trainer logging is periodic and may summarize multiple updates. If the qualified
configuration requires per-step loss, use a loop that passes the same loss
statistic at every step.

Changes to those inputs require a targeted detection check for the new
configuration before using it in a trial. Examples include extra forwards,
partial accumulation windows, skipped optimizer updates, rank aggregation and
sharded activations. Historical efficacy results apply within their original
scope.
