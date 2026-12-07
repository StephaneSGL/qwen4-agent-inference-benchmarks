# Elixir warehouse agent scores

Qwen4-35B-A3B FP8 delivered 560 exact inventory journals and 140 correct order allocations. The DavidAU 27B GGUF delivered 436 exact journals in 65 minutes and left the allocation pending. Among the 436 jouranls both agents delivered, DavidAU got 436 right and Qwen4 got 424. [Paper](https://huggingface.co/datasets/StephaneGSL/elixir-agent-scores/resolve/main/paper/elixir-warehouse-benchmark.pdf)

| Inventory on the RTX PRO 6000, 96 GB | Qwen4 | DavidAU |
| --- | ---: | ---: |
| Assigned / delivered | 576 / 576 | 576 / 436 |
| Correct depot balances out of 4,608 | 4,592 | 3,488 |
| Correct order rows out of 144 | 140 | No plan |
| Observed mission duration | 24 min 55 s | 65 min 00 s |

The two scored runs cost $4.537467 in total. The first DavidAU startup ended before the agent read a journal. Its outcome is recroded separately from the two scored missions. [Progress and VRAM](https://huggingface.co/datasets/StephaneGSL/elixir-agent-scores/resolve/main/figures/comparison.png)

A pending item carries no submitted answer. Counts of correct rows use the assigned workload as their denominator unless the column explicitly names a common or submitted subset. The talbes cover one seeded warehouse shift per system. [Score fields](data-dictionary.json) · [Elixir agent and GPU traces](https://huggingface.co/datasets/StephaneGSL/elixir-agent-traces) · [Elixir warehouse evaluation kit](https://huggingface.co/datasets/StephaneGSL/elixir-agent-reproduction) · [Qwen4 inference stage measurements](https://huggingface.co/datasets/StephaneGSL/qwen4-inference-stage-measurements)
