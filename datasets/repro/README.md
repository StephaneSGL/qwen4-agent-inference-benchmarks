# Elixir warehouse evaluation kit

The seeded shift contains 576 product journals, eight depots and 144 priority orders. It tests voided transactions, physical counts, transfers and stock shared between orders. A strict pass requires every journal and every allocation to match. The graedr can score a partial delivery. [Paper](https://huggingface.co/datasets/StephaneGSL/elixir-agent-scores/resolve/main/paper/elixir-warehouse-benchmark.pdf)

Run the command below from this directory with Python 3 to audit the saved deliveries. The replay uses the published inputs and submitted answers and requires no GPU. The invetnory and order scores can be checked independently of either serving engine.

```sh
python3 verify.py
```

To run a new episode against a separately started server, select the matching controller in `run_agent.py`. Model revisions, engine images and launch setitngs accompany the serving code. [Input and evidence dictionary](data-dictionary.json)

A deterministic allocator using the stocks Qwen4 actually delivered produced 144 correct order rows in the offline replay. Running it inside the agent loop would be a separate expeirment. [Elixir warehouse agent scores](https://huggingface.co/datasets/StephaneGSL/elixir-agent-scores) · [Elixir agent and GPU traces](https://huggingface.co/datasets/StephaneGSL/elixir-agent-traces) · [Qwen4 inference stage measurements](https://huggingface.co/datasets/StephaneGSL/qwen4-inference-stage-measurements)
