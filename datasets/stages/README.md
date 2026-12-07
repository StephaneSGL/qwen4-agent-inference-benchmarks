# Qwen4 inference stage measurements

The December 7 studies cover request tokenization, prompt reuse, sparse attention, routed experts and recurrent state. Stage-level timings and full model trials answer different questions. Hardware, workload and units accompany each measuerment. [Earlier archive of 35 numbered stages](https://github.com/StephaneSGL/qwen4-fp8-vllm-benchmark/tree/main/stages)

With two long agent tasks, CPU request preparation took 410.67 ms in stock SGLang and 88.11 ms with the two tokenizer changes. On one RTX PRO 6000, the separate recurrent-state experiment took 28.70 s for the reference and 19.18 s for ReplaySSM. The arms generated different token counts. Those elapsed times describe the full trajetcories.

Short-prefill attention kernels saved about 86 to 88 microseconds in the four isolated cases. The full-model controls did not establish a stable end-to-end latency gain. The historical H200 Elixir run used a 1,048,576-token window. It is a separate refeernce for the paired RTX study. [Measurement records](studies.csv) · [Elixir warehouse agent scores](https://huggingface.co/datasets/StephaneGSL/elixir-agent-scores) · [Elixir agent and GPU traces](https://huggingface.co/datasets/StephaneGSL/elixir-agent-traces) · [Elixir warehouse evaluation kit](https://huggingface.co/datasets/StephaneGSL/elixir-agent-reproduction)

The litearture tables list figures reported by other authors, with source links, platform details and comparison limits. [Survey methods](literature/METHOD.md)
