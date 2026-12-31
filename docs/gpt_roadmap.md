# MiaoNanoGPT — learning-to-running-model roadmap

Goal: build a small, original, trainable decoder-only GPT in PyTorch while preserving the original encoder-decoder Transformer learning track and existing experiments.

## Repository layout (incremental)

- exercises/: daily, self-contained implementations; TODOs stay unsolved until the learner attempts them.
- experiments/: existing notebooks and explorations; preserve these.
- miaonano/: planned importable model package, split into layers, GPT model, tokenizer/data and generation.
- tests/: planned unit tests for reviewed components and end-to-end smoke tests.
- scripts/: planned training, evaluation and generation entry points.
- configs/: planned reproducible tiny CPU and GPU configurations.
- docs/: notes and roadmap.

Create model files only as modules are implemented and reviewed; the planned paths are not yet runnable.

## Milestones

- [ ] Single-head scaled dot-product attention (Day 1).
- [ ] Multi-head attention, causal mask, output projection, dropout.
- [ ] Token and position embeddings, LayerNorm, residual connections, FFN.
- [ ] Decoder-only GPT blocks and vocabulary logits; retain encoder-decoder as a separate learning track.
- [ ] Tokenizer, autoregressive dataset and next-token cross-entropy objective.
- [ ] Tiny CPU training smoke test, loss decreases on a small fixed example, save/reload checkpoints.
- [ ] Autoregressive generation and deterministic test with fixed seed.
- [ ] Single GPU training, then compare DDP, gradient accumulation and mixed precision.
- [ ] Inference profiling and KV cache; later SFT/LoRA and preference optimization.

## Daily workflow

1. Write the exercise independently in exercises/ (no AI-completed solutions before the attempt).
2. Commit the attempt; review the code and tensor shapes together.
3. Run correctness tests, including non-default shapes and gradients where appropriate.
4. Promote approved reusable components into the model package with tests; preserve the exercise history.
5. Update the milestone and continue from actual learning progress.

## Definition of a runnable GPT

A tiny model can tokenize a supplied text corpus, run next-token training, save and reload its checkpoint, and generate text on CPU. Training and generation commands will be documented when their implementation works. GPUs and distributed training are a later extension, not a prerequisite.

## Current exercise

[Day 1: Single-head self-attention](../exercises/attention/day01_self_attention.py). Complete the TODOs before moving on to multi-head attention.
