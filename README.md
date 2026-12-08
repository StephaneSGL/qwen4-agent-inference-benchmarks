# Qwen4 agent inference benchmarks

A warehouse agent has to close 576 inventory journals across eight depots, then allocate stock to 144 orders in priority order. Under the same 65-minute dealdine, Qwen4 returned the entire release in 24 min 55 s. DavidAU reached the deadline with 436 journals and had yet to submit the order plan.

| Elixir, December 7, 2026 | Qwen4-35B-A3B FP8, SGLang | DavidAU Qwen3.8-27B Q8_0, llama.cpp |
| --- | ---: | ---: |
| Exact journals / submitted / assigned | 560 / 576 / 576 | 436 / 436 / 576 |
| Exact journals on the same 436 documents | 424 | 436 |
| Exact order rows / assigned | 140 / 144 | No plan submitted |
| Peak sampled VRAM, GiB | 93.54 | 45.47 |
| GPU charge for the scored run, USD | 1.466656 | 3.070811 |

Each system ran one trajectory with a 262,144-token context on an NVIDIA RTX PRO 6000 Blackwell Server Edition. Both missed the strict pass. The comaprison covers the deployed configurations, including their models, tokenizers, engines and decoding settings. [Download the paper](https://raw.githubusercontent.com/StephaneSGL/qwen4-agent-inference-benchmarks/main/paper/elixir-warehouse-benchmark.pdf)

[![Inventory progress and GPU memory during the two missions](figures/comparison.png)](figures/comparison.png)

## Data and software

| Collection | GitHub | Hugging Face |
| --- | --- | --- |
| Elixir warehouse agent scores | [Files](datasets/scores/README.md) | [Dataset](https://huggingface.co/datasets/StephaneGSL/elixir-agent-scores) |
| Elixir agent and GPU traces | [Files](datasets/traces/README.md) | [Dataset](https://huggingface.co/datasets/StephaneGSL/elixir-agent-traces) |
| Elixir warehouse evaluation kit | [Files](datasets/repro/README.md) | [Dataset](https://huggingface.co/datasets/StephaneGSL/elixir-agent-reproduction) |
| Qwen4 inference stage measurements | [Files](datasets/stages/README.md) | [Dataset](https://huggingface.co/datasets/StephaneGSL/qwen4-inference-stage-measurements) |

A stock-balance check flagged all 16 incorrect Qwen4 journals with zero false alarms on its other 560. An offline allocator using that model's own submitted stock got every order right, including the four the agent missed. These chceks ran after grading. [Evaluation kit](datasets/repro/README.md)

The earlier arcihve includes the 35 numbered pipeline stages, their measurement conditions and the vLLM reference runs. The stage collection here extends that record with CPU tokenizer measurements, GPU kernels, serving trials and a separate long-context H200 run. [Numbered stages](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark/tree/main/stages) · [Earlier benchmark on Hugging Face](https://huggingface.co/datasets/StephaneGSL/qwen4-fp8-vllm-benchmark)
