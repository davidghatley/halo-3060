# halo-3060

Measurements of [Halo](https://github.com/whitecircle/halo) v1.3.0rc2 single-GPU LoRA and QLoRA training (Qwen3-4B) on one RTX 3060 12 GB.

- QLoRA recipe runs as shipped: 7.69 GiB peak, 739 tokens/s.
- LoRA recipe fits with batch 1 x accumulation 16 plus the fused linear cross-entropy loss: 9.95 GiB peak, 775 tokens/s.
- Per-step loss matches the H100 reference logs from whitecircle/halo#238 within 0.002.

Full tables, environment, failures and limits: [RESULTS.md](RESULTS.md). Configs with diffs are in `configs/`, raw logs in `logs/`, and `scripts/reproduce.sh` reruns the cases. One run per case.
