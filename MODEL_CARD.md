# Model Card: Cyber-Brain V28.4.3

## Intended use

Paper experiments, architecture research, reproducibility studies, and controlled evaluation.

## Architecture

A single PoC architecture with four fixed expert slots, eight explicit intents, selective multi-timescale EMA state, immutable guard checks, bounded hybrid temperature, ambiguity-safe reverse-indexed direct copy, and a deterministic integer arithmetic executor.

## Important distinction

Exact copy is guaranteed only after the correct source span is selected. Arithmetic system accuracy on supported grammar comes from the deterministic executor. Neural arithmetic accuracy remains experimental.

## Limitations

Not production-ready. Not certified for autonomous security decisions. Structured controlled evaluation does not establish universal semantic retrieval, broad reasoning, long-context generalization, or real-world robustness.
