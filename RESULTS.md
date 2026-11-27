# Halo 1.3.0rc2 single-GPU LoRA/QLoRA on an RTX 3060 12 GB

Measured 2026-11-27 on one desktop RTX 3060 12 GB (Ampere, sm_86) that also drives the display.
Every number below comes from the raw logs in `logs/<case>/` (`console.log` is Halo's full output,
`smi.csv` is `nvidia-smi` sampled every 500 ms, `steps.tsv`/`summary.json` are parsed from them by
`scripts/analyze.py`). One run per case unless a row says otherwise.

## Conclusions

1. **The shipped QLoRA recipe runs unchanged on 12 GB.** `qwen3-4b-ultrachat-qlora.yaml` (only
   `--report_to=none` and a step limit added) trains at **87.7 s per optimizer step, 739 tokens/s**, peaking at
   **7.69 GiB** allocated / 8.07 GiB reserved (PyTorch) and **9,402 MiB** on the whole card per `nvidia-smi`
   (8,410 MiB for the training process; the desktop holds ~1 GB).
2. **Its losses match #238's H100 reference.** On the same data slice as #238 (`--dataset_ratio=0.02`, 6 steps)
   the per-step loss differs from #238's H100 run by at most 0.001.
3. **The shipped LoRA recipe does not fit 12 GB, and neither does #238's batch-1 fix.** As shipped (batch 4) it
   OOMs in step 1; at `--per_device_train_batch_size=1 --gradient_accumulation_steps=16` it still OOMs in step
   1, in `ForCausalLMLoss` → `logits.float()` (a 2.32 GiB fp32 logits plane on top of 9.65 GiB allocated).
4. **One documented Liger switch makes LoRA fit.** Batch 1 × accumulation 16 plus
   `liger_kernel_config: {cross_entropy: false, fused_linear_cross_entropy: true}` peaks at **9.95 GiB**
   allocated (11,466 MiB card total), runs at 83.6 s/step (775 tokens/s over 18 steps of a 20-step run), and matches #238's H100 batch-1 LoRA
   losses within 0.002.
5. **The same switch cuts the QLoRA recipe's peak from 7.69 to 4.92 GiB** with identical losses and speed.
6. **A 300-step QLoRA run trains sanely**: mean loss over steps 1–30 is 1.222, over steps 271–300 0.992; no
   crash, no NaN, temperature max 76 °C.
7. **MFU/TFLOP/s read 0**: Halo logs "Could not detect the GPU model, so MFU, S-MFU and TFLOP/s are reported as
   0." The RTX 3060 (and the 3090/4090 the docs name) are not in `GPU_PEAK_FLOPS` — same gap as #238 §2.
8. **Environment caveat**: Docker's data-root on this host is on a full root disk and moving it needs sudo, so
   the image was not `docker pull`ed. It was streamed from ECR (every layer's sha256 checked against the
   manifest) into a directory and run with bubblewrap, with the GPU device nodes and driver libraries mounted
   the way the NVIDIA CDI spec does it. 2.51 GB of profiler/TensorRT/static-library files were left out to fit
   the disk (`env/excluded.tsv.gz`). Same Python stack, same Halo commit as the image; not literally
   `docker run`.

## Measurements

Step time and tokens/s are Halo's `step_time_seconds` / `step_tokens_per_second` (EfficiencyCallback),
mean ± sample stdev over the steps listed, excluding the first two optimizer steps as warmup. Peak allocated
is Halo's `training_peak_allocated_gb` (= `torch.cuda.max_memory_allocated`, GiB); reserved is
`torch.cuda.memory_reserved` at the last step. "Card peak" is the max `memory.used` over all `nvidia-smi`
samples (includes ~980 MiB used by the desktop before the run); "proc peak" is the training process only.

| Case | Config (see `configs/ran/<case>.diff`) | Outcome | Attention | s/step | tokens/s | Peak alloc GiB | Reserved GiB | Card peak MiB | Proc peak MiB |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `qlora-shipped` | QLoRA as shipped, 20 steps | completed | flash_attention_2 | 87.70 ± 1.35 (84.99–88.96, n=18) | 738.9 ± 3.8 | 7.69 | 8.07 | 9,402 | 8,410 |
| `qlora-238match` | QLoRA as shipped, `--dataset_ratio=0.02`, 6 steps | completed | flash_attention_2 | 88.36 (88.13–88.76, n=4) | 737.6 (avg) | 7.69 | 8.07 | 9,400 | 8,408 |
| `qlora-ga1-300` | QLoRA, `--gradient_accumulation_steps=1`, 300 steps | completed | flash_attention_2 | 5.49 ± 0.34 (n=298; one step = one packed 4k row) | 737.3 ± 16.2 | 7.45 | 7.79 | 9,120 | 8,128 |
| `qlora-flce-238match` | QLoRA + Liger FLCE, ratio 0.02, 6 steps | completed | flash_attention_2 | 87.71 (87.49–88.09, n=4) | 743.0 | 4.92 | 5.06 | 6,320 | 5,328 |
| `lora-shipped` | LoRA as shipped (batch 4 × acc 4) | **OOM, step 1** | flash_attention_2 | – | – | – | – | 11,828 | 10,846 |
| `lora-bs1` | LoRA, batch 1 × acc 16 (#238's fix) | **OOM, step 1** | flash_attention_2 | – | – | – | – | 11,030 | 10,048 |
| `lora-12gb-238match` | LoRA, batch 1 × acc 16 + Liger FLCE, ratio 0.02, 6 steps | completed | flash_attention_2 | 84.66 (84.43–84.85, n=4) | 769.9 | 9.95 | 10.06 | 11,444 | 10,452 |
| `lora-12gb` | same, full dataset, 20 steps | completed | flash_attention_2 | 83.64 ± 1.26 (81.07–85.15, n=18) | 774.7 ± 4.2 | 9.95 | 10.08 | 11,466 | 10,474 |

`smoke-qlora` (5 steps, shipped QLoRA) was the first run; it matched `qlora-shipped` (88.1 s/step, 7.69 GiB)
and was stopped by me during the end-of-training evaluation, see "Problems" below.

### Loss against #238's H100 runs (same data slice: `--dataset_ratio=0.02`, 6 steps)

Reference values are from https://github.com/tatlilimon/halo-small-gpu-check `results/1/` (copied to
`ref238/`; #238 used `hopper-1.3.0rc1` on H100, this run `blackwell-1.3.0rc2` on the 3060).

| Recipe | Run | step 1 | 2 | 3 | 4 | 5 | 6 | max abs diff |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| QLoRA | #238 H100 | 1.593 | 1.865 | 1.765 | 1.579 | 1.601 | 1.544 | ref |
| QLoRA | RTX 3060 | 1.594 | 1.865 | 1.765 | 1.579 | 1.601 | 1.545 | 0.001 |
| QLoRA + FLCE | RTX 3060 | 1.594 | 1.865 | 1.765 | 1.579 | 1.601 | 1.544 | 0.001 |
| LoRA batch 1 | #238 H100 | 1.572 | 1.865 | 1.761 | 1.567 | 1.587 | 1.535 | ref |
| LoRA batch 1 + FLCE | RTX 3060 | 1.572 | 1.865 | 1.761 | 1.568 | 1.587 | 1.537 | 0.002 |

### 300-step QLoRA loss (`qlora-ga1-300`, 1 packed row per optimizer step, warmup 32, cosine to 300)

| Steps | 1–30 | 31–60 | 61–90 | 91–120 | 121–150 | 151–180 | 181–210 | 211–240 | 241–270 | 271–300 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean loss | 1.222 | 1.007 | 0.986 | 1.037 | 1.019 | 0.904 | 1.007 | 1.038 | 1.005 | 0.992 |

The loss drops over the first ~60 steps and then holds near 1.0, which is what a single-row-per-step LoRA on
an already instruction-tuned model looks like; per-step values are in `logs/qlora-ga1-300/steps.tsv`. The 20-step
shipped run (16 rows per step) goes from 1.693 at step 1 to 1.028 at step 20 (`logs/qlora-shipped/steps.tsv`);
the 20-step 12 GB LoRA run from 1.675 to 1.012 (`logs/lora-12gb/steps.tsv`).

## Minimal changes for 12 GB

- **QLoRA recipe: none.** Only `--report_to=none` (no W&B key; the quickstart says to add it) and a step limit.
- **LoRA recipe:** `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 16` (same rows per optimizer
  step as shipped) **and** `liger_kernel_config: {cross_entropy: false, fused_linear_cross_entropy: true}`. The
  batch change alone is not enough on 12 GB. Full file: `configs/qwen3-4b-ultrachat-lora-12gb.yaml`, diff
  `configs/qwen3-4b-ultrachat-lora-12gb.diff`. Rank, sequence length, quantization and attention backend were
  not changed; FA2 is selected automatically and works on sm_86.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` was set for every run, as the recipe headers say.

## Problems found

1. **MFU reported as 0** on the RTX 3060 (`halo.callbacks.efficiency - Could not detect the GPU model, so MFU,
   S-MFU and TFLOP/s are reported as 0.`). `halo/hardware.py` `GPU_PEAK_FLOPS` has H100/H200/B200/GB200/B300/
   A100/A6000 only; the install doc's row names RTX 3090/4090, which are missing too. Extends #238 §2.
2. **LoRA recipe OOM at batch 1 on 12 GB** (traceback excerpt below; full in `logs/lora-bs1/console.log`).
   Nothing in the LoRA recipe, the quickstart's hardware column ("1 GPU") or the install table says how much
   memory it needs or that FLCE is the lever; the README mentions "the fused loss" only for Qwen3-8B at 32k.
3. **End-of-run evaluation is long on small cards.** With `eval_strategy: steps` (as shipped) and a
   `--max_steps` override, the Trainer evaluates at the last step: 602 packed eval rows; tqdm showed 1.76 s/row
   and `[03:51<13:47]` at row 131, i.e. roughly 18 minutes of evaluation after a 7-minute, 5-step smoke run on the
   3060 (`logs/smoke-qlora/console.log`; I stopped it at row 153). Not a bug; worth one line next to
   the `--report_to=none` tip (`--eval_strategy=no` for smoke runs). #238 also passed `--eval_strategy=no`.
4. **Image size is not in the install doc.** `blackwell-1.3.0rc2` is 14.25 GB compressed (118 layers) and about
   22.7 GB unpacked (20.19 GB extracted here + 2.51 GB left out). The doc's step 4 says to point caches at a
   large disk but not that Docker's own data-root needs this much room.
5. Noise, not a failure: every run logs two Liger warnings, `Backend impl 'liger_kernel.ops.backends._ascend.rope'
   ... could not be imported: ImportError: cannot import name 'tanh' from 'triton.language.math'` (and the same
   for `cross_entropy`). Training is unaffected.

OOM excerpt (`lora-bs1`, LoRA at batch 1 × acc 16, step 1):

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

`lora-shipped` (batch 4) fails in the LoRA forward instead: `Tried to allocate 304.00 MiB ... 10.21 GiB is
allocated by PyTorch` (`logs/lora-shipped/console.log`).

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3060, 12,288 MiB (11.67 GiB usable per torch), sm_86, VBIOS 94.06.25.40.0C, 170 W limit, also the display GPU |
| Driver | 615.78.08 (CUDA UMD 13.4), meets the docs' R580+ |
| Host | Omarchy (Arch-based), kernel 7.2.15-1-omarchy, i5-12500, 62 GB RAM |
| Docker / toolkit | Docker 29.9.2, NVIDIA Container Toolkit 1.20.1 (CDI spec present) — not used for the run, see above |
| Runner | bubblewrap 0.13.1, `scripts/run_in_rootfs.sh` |
| Image | `public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2`, manifest digest `sha256:6b87f12036a1e8252652268d13208b01a603b9950fc4853149e9f6e726a6eb30` (same digest as `:blackwell` on 2026-11-27), config `sha256:e9ed3d48521f5fb5ae34257850d1d1b375c15cb8fdfed26325827c180adb89ba`, created 2026-11-26, label version 1.3.0rc2, revision 9f32a5f70 |
| Halo | 1.3.0rc2, repo at tag `v1.3.0rc2` = `9f32a5f707f0580d5fa0ced4182c52706e817c9f`, mounted at `/workspace` |
| Stack in image | Ubuntu 24.04.4, Python 3.12.3, torch 2.11.0+cu130, flash_attn 2.7.4.post1, transformers 5.23.0, trl 1.14.2, peft 0.18.1, bitsandbytes 0.49.2, accelerate 1.11.0, datasets 4.8.5, triton 3.6.0 (NGC build) |
| Model | `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f17c01a7cc42f958dc650907174af0554` (Apache-2.0, ungated) |
| Data | `HuggingFaceH4/ultrachat_200k` @ `8049631c405ae6576f93f445c6b8166f76f5505a` (MIT, ungated), split `train_sft` |

Captures: `env/host.txt`, `env/nvidia-smi.txt`, `env/container.txt`, `env/image_config.json`,
`env/manifest_top.json`, `env/layers.tsv` (per-layer bytes written/skipped), `env/excluded.tsv.gz`.

## How it was run

```bash
# once
python3 -I scripts/fetch_rootfs.py blackwell-1.3.0rc2 /mnt/work/halo-3060/rootfs /mnt/work/halo-3060/fetch-state
git clone https://github.com/whitecircle/halo /mnt/scratch/halo-3060/src   # HEAD was v1.3.0rc2
HF_HOME=/mnt/scratch/halo-3060/hf uv run --no-project --with huggingface_hub python scripts/download_hf.py
# all cases (each takes the shared GPU lock through ~/anime-pipeline/tools/gpu_run on its own)
scripts/reproduce.sh qlora-shipped lora-shipped lora-bs1 qlora-ga1-300 \
                     qlora-238match lora-12gb-238match qlora-flce-238match lora-12gb
python3 scripts/effective_configs.py   # writes configs/ran/<case>.yaml and .diff
```

Each case is `halo launch sft <config> --report_to=none --output_dir=<scratch> <overrides>
--eval_strategy=no --save_strategy=no --enable_efficiency_metrics=true --report_mfu_diagnostics=true`
(exact line in `logs/<case>/cmd.txt`). On a normal Docker host the same line runs in
`docker run --gpus all --ipc=host ... public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc2`.

## Not done / limits

- One card, one run per case; no repeat pass, so no run-to-run spread for the 3060 beyond the per-step spread.
- No checkpoint saving or evaluation measured (`--save_strategy=no --eval_strategy=no`).
- SDPA vs FA2 not compared; rank, sequence length and quantization variants not tried (not needed to fit).
- No 8 GB card was tested, so the 4.92 GiB QLoRA+FLCE peak says nothing measured about 8 GB cards.
- Not run through `docker run` itself (see conclusion 8).
