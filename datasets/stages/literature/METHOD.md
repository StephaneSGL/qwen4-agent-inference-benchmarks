# Published Qwen4 measurements

The survey closed on 7 December 2026. Its source register contains 20 entries. A source can contribute more than one workload or operating point. The entries describe public reports available to the survey. They do not form an exhaustive inventory of Qwen4 research.

| File | Contents |
| --- | --- |
| [survey-sources.csv](survey-sources.csv) | The source register, with a model, workload, hardware or service, provenance and URL for each entry. |
| [external-reported-values.csv](external-reported-values.csv) | 44 individual measurements reported by external authors. Each row records a value, its unit and an operating condition. |
| [official-chart-values.csv](official-chart-values.csv) | Twelve scores transcribed from the Qwen4-35B-A3B series of Qwen's launch chart. Each row identifies the source image and the digest recorded by the survey. |
| [earlier-project-values.csv](earlier-project-values.csv) | Four historical results from the project's previously published RTX PRO 6000 benchmark. Four of eight responses per arm reached the 256-token cap. |
| [publisher-described-models.csv](publisher-described-models.csv) | Eleven selected derivatives and draft checkpoints. Each publisher's model card was available at its recorded revision and matched its archived SHA-256. The transformation categories describe the publishers' methods. |

The tables keep the publisher's units. The launch chart uses a benchmark score for eleven tests and Elo for AA-Briefcase. A score repeated on the chart and an evaluator's page can come from the same run. The warm follow-up latency on the two-RTX-3090 system measures an agent turn. Only its cold figure is labeled time to first token. The two Basalt decode rates come from the RTX 5090, while the separate five-item quality check used an RTX PRO 5000.

Match model revision, precision, concurrency, cache state, input length and timing boundaries before comparing throughput. Single-stream decode, aggregate throughput and end-to-end output rate answer different questions. For PolyStrata, the register links to per-request observations from the RX 7900 XTX report. The frozen survey supplied no single numerical summary for that row.

The Elixir warehouse study appears in the project's agent datasets. This directory contains cited reports and bibliographic metadata. The numerical entries retain their original attribution and the model references link to their publishers' cards. The catalog records evidence of publication. It does not independently establish training provenance, checkpoint equivalence or model quality.
