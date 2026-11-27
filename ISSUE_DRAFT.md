<!-- Draft for github.com/whitecircle/halo, Documentation template. Not filed. Review first. -->

**Title:** [docs] Single-GPU LoRA/QLoRA on a 12 GB RTX 3060: measurements, and the LoRA recipe fits only with the fused loss

## Page / section

- `human-docs/installation.md`, image table: "A100, RTX 3090 / 4090 (single GPU, LoRA/QLoRA) | `halo:blackwell` | Flash Attention 2 / SDPA; no DeepEP; not validated"
- README, "Memory and PEFT"; `human-docs/quickstart.md` recipe table
- `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml`
- `halo/hardware.py` (`GPU_PEAK_FLOPS`)

Checked at `v1.3.0rc2` (9f32a5f) with `public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2`
(digest `sha256:6b87f12036a1e8252652268d13208b01a603b9950fc4853149e9f6e726a6eb30`).

## What's wrong or missing

This extends #238, which covered A10/A10G, L4, L40S and A100 and left consumer cards out. I ran the two
Qwen3-4B recipes on one RTX 3060 12 GB (Ampere sm_86, driver 615.78.08, also driving a desktop that holds about
1 GB). I used #238's settings where I could: `--report_to=none --eval_strategy=no --save_strategy=no
--enable_efficiency_metrics=true`, and `--dataset_ratio=0.02 --max_steps=6` for the loss comparison against
#238's H100 logs. Each case ran once. Configs, commands, raw logs and nvidia-smi samples:
https://github.com/davidghatley/halo-3060

| Case | Outcome | s/step | tokens/s | Peak allocated, GiB | Reserved, GiB | nvidia-smi, whole card, MiB |
|---|---|---:|---:|---:|---:|---:|
| QLoRA as shipped (20 steps, full dataset) | completed | 87.70 (84.99 to 88.96) | 739 | 7.69 | 8.07 | 9,402 |
| QLoRA as shipped, ratio 0.02, 6 steps | completed | 88.36 (88.13 to 88.76) | 738 | 7.69 | 8.07 | 9,400 |
| LoRA as shipped (batch 4 × acc 4) | OOM in step 1 | | | | | |
| LoRA, `--per_device_train_batch_size=1 --gradient_accumulation_steps=16` | OOM in step 1 | | | | | |
| LoRA, batch 1 × acc 16 + fused linear cross-entropy (20 steps, full dataset) | completed | 83.64 (81.07 to 85.15) | 775 | 9.95 | 10.08 | 11,466 |
| LoRA, batch 1 × acc 16 + fused linear cross-entropy, ratio 0.02, 6 steps | completed | 84.66 (84.43 to 84.85) | 770 | 9.95 | 10.06 | 11,444 |
| QLoRA + fused linear cross-entropy, ratio 0.02, 6 steps | completed | 87.71 (87.49 to 88.09) | 743 | 4.92 | 5.06 | 6,320 |

s/step and tokens/s are Halo's `step_time_seconds`/`step_tokens_per_second`, averaged over the steps after the
first two (the range is min to max). Peak allocated is `training_peak_allocated_gb`. The nvidia-smi column is
the highest `memory.used` sampled every 500 ms, including the desktop's ~980 MiB. Flash Attention 2 was
selected automatically in every run.

The QLoRA recipe runs unchanged. Its per-step loss matches #238's H100 run (`results/1/qlora_h100`) within 0.001:

```
H100 (#238): 1.593 1.865 1.765 1.579 1.601 1.544
RTX 3060:    1.594 1.865 1.765 1.579 1.601 1.545
```

A longer QLoRA run (accumulation 1, 300 steps, one packed 4k row per step) ran without errors at 5.49 s/step
and 737 tokens/s. Its mean loss went from 1.222 over steps 1 to 30 to 0.992 over steps 271 to 300.

Three things came up.

### 1. The LoRA recipe needs the fused loss on 12 GB; batch 1 alone is not enough

#238's override (`--per_device_train_batch_size=1 --gradient_accumulation_steps=16`, 12.76 GiB there) still
runs out of memory in the first step on a 12 GB card. It fails where the loss upcasts the logits:

```
File "/workspace/halo/trainers/sft.py", line 170, in compute_loss
File ".../transformers/models/qwen3/modeling_qwen3.py", line 485, in forward
    loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
File ".../transformers/loss/loss_utils.py", line 61, in ForCausalLMLoss
    logits = logits.float()
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.32 GiB. GPU 0 has a total capacity of 11.67 GiB
of which 925.00 MiB is free. Including non-PyTorch memory, this process has 9.81 GiB memory in use. Of the
allocated memory 9.65 GiB is allocated by PyTorch, and 27.08 MiB is reserved by PyTorch but unallocated.
```

The Liger switch from `agent-docs/optimization/liger-kernels.md` fixes it. Adding

```yaml
liger_kernel_config:
  cross_entropy: false
  fused_linear_cross_entropy: true
```

to the batch-1 config brings the peak to 9.95 GiB. The per-step loss then matches #238's H100 batch-1 LoRA run
(`results/1/lora_batch1_h100`) within 0.002:

```
H100 (#238): 1.572 1.865 1.761 1.567 1.587 1.535
RTX 3060:    1.572 1.865 1.761 1.568 1.587 1.537
```

On the same card the same switch also lowers the QLoRA recipe's peak from 7.69 to 4.92 GiB, with the same
losses and speed. The user-facing docs mention "the fused loss" only for Qwen3-8B at 32k (README), and the
quickstart lists the LoRA recipe as "1 GPU" with no memory figure.

### 2. MFU is 0 on the RTX 3060

`halo.callbacks.efficiency - Could not detect the GPU model, so MFU, S-MFU and TFLOP/s are reported as 0.`
This is the same gap as #238 §2. The RTX 3090 and 4090, which the install table names, are not in
`GPU_PEAK_FLOPS` either.

### 3. Two smaller doc gaps for small-card first runs

- With the shipped `eval_strategy: steps` and a `--max_steps` override, the Trainer evaluates at the last step.
  That is 602 packed eval rows at about 1.75 s each on the 3060, roughly 18 minutes after a 7-minute 5-step
  smoke run. The quickstart already suggests `--report_to=none`, and `--eval_strategy=no` could sit next to it.
- The install doc doesn't give the image size: `blackwell-1.3.0rc2` is 14.25 GB compressed and about 22.7 GB
  unpacked. Step 4 says to put caches on a large disk, but Docker's own data-root needs room too.

## Suggested fix

1. Change the installation table row to "A100, RTX 3060 / 3090 / 4090 (single GPU, LoRA/QLoRA)", or add a note under it:

   > On a 12 GB Ampere card (measured on an RTX 3060), the Qwen3-4B QLoRA recipe runs as shipped (7.7 GiB peak).
   > The LoRA recipe needs `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 16` and
   > `liger_kernel_config: {cross_entropy: false, fused_linear_cross_entropy: true}` (10.0 GiB peak).
   > Not validated.

2. Put the same memory note in the LoRA recipe header. That would also cover #238's part 1.
3. Add RTX 3060/3090/4090 to `GPU_PEAK_FLOPS` (or reword the warning), together with #238's A10/L4/L40S, from
   whichever spec source you use for the existing rows.
4. Optionally, add `--eval_strategy=no` to the quickstart's smoke-run tip and the image size to the install doc.

I can send a PR for 1 and 2 if you'd like them.

## Limits of these measurements

One card and one run per case, with no repeat pass. No saving or evaluation was measured, and SDPA, other
ranks and other sequence lengths were not tried. The desktop shared the GPU during the runs.

The image was not run through `docker run`. On this host Docker's data-root sits on a full root disk and
moving it needs root, so I streamed the image layers from ECR, checked each against the manifest's sha256, and
ran the unpacked rootfs with bubblewrap. I mounted the GPU device nodes and the driver's compute libraries the
way the NVIDIA CDI spec does, and used the image's ENV and entrypoint. To fit the disk I left out 2.51 GB of
Nsight, TensorRT, large static libraries and the NGC PyTorch source tree. The Python stack (torch
2.11.0+cu130, flash_attn 2.7.4.post1, transformers 5.23.0, bitsandbytes 0.49.2) and the Halo commit are the
image's. The losses match #238's Docker runs, but this is not literally the documented `docker run` path.

AI disclosure: I used Claude Code (Anthropic's Claude) to set up and run the measurements and to draft this
report. The numbers were checked against the raw logs, which are in the linked repository.
