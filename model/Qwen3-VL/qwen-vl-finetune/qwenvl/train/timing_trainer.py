"""
Custom Trainer with detailed step timing for bottleneck diagnosis
"""
import time
import torch
from transformers import Trainer
from typing import Dict, Optional


class TimingTrainer(Trainer):
    """Trainer with detailed step-level timing to diagnose bottlenecks"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timing_enabled = True
        self.timing_warmup_steps = 5  # Skip first N steps for warmup
        self.step_count = 0

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Override training_step to add detailed timing"""

        if not self.timing_enabled or self.step_count < self.timing_warmup_steps:
            self.step_count += 1
            return super().training_step(model, inputs, num_items_in_batch)

        # Start timing
        step_start = time.time()
        torch.cuda.synchronize()

        # Time: Data preparation (already loaded, but measure any preprocessing)
        data_start = time.time()
        model.train()
        inputs = self._prepare_inputs(inputs)
        torch.cuda.synchronize()
        data_time = time.time() - data_start

        # Time: Forward pass
        forward_start = time.time()
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
        torch.cuda.synchronize()
        forward_time = time.time() - forward_start

        # Time: Backward pass
        backward_start = time.time()
        if self.args.n_gpu > 1:
            loss = loss.mean()

        # DeepSpeed doesn't support num_items_in_batch in backward
        kwargs = {}
        if self.args.gradient_accumulation_steps > 1 and not self.deepspeed:
            kwargs["num_items_in_batch"] = num_items_in_batch

        self.accelerator.backward(loss, **kwargs)
        torch.cuda.synchronize()
        backward_time = time.time() - backward_start

        # Time: Optimizer step (only happens every gradient_accumulation_steps)
        optimizer_start = time.time()
        # The actual optimizer.step() is called in training loop, not here
        # But we can measure the time until this function returns
        torch.cuda.synchronize()
        optimizer_time = time.time() - optimizer_start

        total_time = time.time() - step_start

        # Log timing every step
        if self.state.global_step % self.args.logging_steps == 0:
            if self.args.local_rank in [0, -1]:
                print(f"\n[TIMING] Step {self.state.global_step}")
                print(f"  Data prep:  {data_time:.3f}s ({data_time/total_time*100:.1f}%)")
                print(f"  Forward:    {forward_time:.3f}s ({forward_time/total_time*100:.1f}%)")
                print(f"  Backward:   {backward_time:.3f}s ({backward_time/total_time*100:.1f}%)")
                print(f"  Other:      {optimizer_time:.3f}s ({optimizer_time/total_time*100:.1f}%)")
                print(f"  Total:      {total_time:.3f}s")
                print(f"  Loss:       {loss.item():.4f}")

        self.step_count += 1
        return loss.detach() / self.args.gradient_accumulation_steps


class DetailedTimingTrainer(Trainer):
    """Even more detailed timing including optimizer and communication"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timing_warmup_steps = 5
        self.step_count = 0
        self.iter_start_time = None

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Training step with timing"""
        step_start = time.time()
        torch.cuda.synchronize()

        loss = super().training_step(model, inputs, num_items_in_batch)

        torch.cuda.synchronize()
        step_time = time.time() - step_start

        if self.step_count >= self.timing_warmup_steps:
            if self.args.local_rank in [0, -1]:
                print(f"[TIMING] Step {self.state.global_step}: {step_time:.3f}s")

        self.step_count += 1
        return loss

    def _inner_training_loop(self, *args, **kwargs):
        """Override inner loop to measure full iteration time including optimizer"""
        # Store original methods
        original_training_step = self.training_step

        def timed_training_step(model, inputs, num_items_in_batch=None):
            if self.iter_start_time is None:
                self.iter_start_time = time.time()
            return original_training_step(model, inputs, num_items_in_batch)

        self.training_step = timed_training_step

        try:
            return super()._inner_training_loop(*args, **kwargs)
        finally:
            self.training_step = original_training_step
