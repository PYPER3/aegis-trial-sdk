"""Exercise the actual Trainer callback dispatcher with no Core or downloads."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("torch", "transformers", "accelerate")),
    "Trainer extra is not installed",
)
class TrainerRuntimeTests(unittest.TestCase):
    def test_accumulation_brackets_all_training_forwards(self):
        import torch
        from transformers import Trainer, TrainerCallback, TrainingArguments

        from aegis.integrations import AegisCallback

        calls = []

        class Monitor:
            def begin_step(self, step):
                calls.append(("begin", step))

            def end_step(self, *, metrics):
                calls.append(("end", metrics["trainer_step"]))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(1, 1)

            def forward(self, inputs, labels):
                calls.append(("forward",))
                logits = self.linear(inputs)
                return {"loss": (logits - labels).square().mean(), "logits": logits}

        rows = [{"inputs": torch.tensor([1.0]), "labels": torch.tensor([0.0])}] * 4
        callback = AegisCallback(Monitor())
        self.assertIsInstance(callback, TrainerCallback)
        with tempfile.TemporaryDirectory() as output:
            trainer = Trainer(
                model=Model(),
                args=TrainingArguments(
                    output_dir=output,
                    use_cpu=True,
                    per_device_train_batch_size=1,
                    gradient_accumulation_steps=2,
                    num_train_epochs=1,
                    save_strategy="no",
                    report_to=[],
                    disable_tqdm=True,
                ),
                train_dataset=rows,
                callbacks=[callback],
            )
            trainer.train()

        self.assertEqual(
            calls,
            [
                ("begin", 0), ("forward",), ("forward",), ("end", 1),
                ("begin", 1), ("forward",), ("forward",), ("end", 2),
            ],
        )
