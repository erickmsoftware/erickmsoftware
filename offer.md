# Remote GPU inference audits and optimization sprints

Erick Murillo · [GitHub @erickmsoftware](https://github.com/erickmsoftware) · [X @erickm76](https://x.com/erickm76)

For teams that serve their own models, especially with vLLM on NVIDIA SM120/SM121 GPUs such as GB10. All work is remote and delivered through a private Git repository. AI agents write most of the code and run the tests. I scope the work, review the results and am your point of contact.

Prices below are starting prices. You receive a fixed quote for the agreed scope before work begins.

| | **1. Profiling audit** | **2. Optimization sprint** | **3. Async support retainer (optional)** |
|---|---|---|---|
| **Price** | From **$900** | From **$2,700** for 1 week; from **$4,500** for 2 weeks | From **$720/month** for up to 8 hours |
| **Scope** | One model on one GPU, with one agreed workload. Profiling only; no optimization. | One model and one agreed workload on one GPU, or a multi-GPU setup quoted separately. Implement the highest-value fixes found by profiling. | Questions about delivered work, checking it after vLLM, driver or model updates, and small fixes to those changes. Up to 8 hours per month. |
| **Deliverables** | Profiler output, current baseline numbers, and a ranked list of opportunities with estimated value, effort and risk. A recommendation to stop if the model is already near its limits. | Before/after end-to-end benchmark, profile, code changes, correctness checks (0-ULP bit-exact where the change should preserve results; otherwise an agreed tolerance and a quality test), raw logs, and patches prepared for upstream submission. Ties and losses are reported. | Written answers and short notes on each request, with a monthly summary of time used. |
| **Timeline** | 3–5 days after access is ready. | 1 week for a small, well-defined target; 2 weeks otherwise. | Month to month; initial reply within 2 business days. Cancel before the next month. No on-call or paging. |
| **If there is no speedup** | The audit is still a complete deliverable and is billed in full. If I fail to deliver the agreed audit, I refund the fee. | No numeric speedup is guaranteed. If the agreed end-to-end target is not met, or no change passes the correctness checks, you still receive all results and choose either a **25% refund** of the sprint fee or a **credit of 50%** toward another sprint within 90 days. | If a request produces no improvement, the time spent still counts and I explain the findings. If I don't complete the month's requested work through my own fault, I credit or refund the affected time. |
| **What you provide** | Access to the model and weights, launch configuration, software versions, representative or synthetic workloads, and a dedicated test window on your GPU or permission to run on mine. | The same inputs, plus an agreed baseline, success metric and correctness criteria. An earlier audit can supply these. Written approval to use AI agents on your code and data, and separate approval before any upstream PR. | Access to the repository and a way to reproduce issues, test windows for updates, and one contact for questions. |

**Working terms.** Before a sprint we agree in writing on the benchmark and the target: an end-to-end improvement larger than run-to-run variation, or a capacity gain if capacity is the goal. A kernel microbenchmark alone does not count. Live services are changed only with your approval. Your code and data stay private unless you approve publishing them. Upstream maintainers decide whether to merge; I don't promise a merge. Work outside the agreed scope needs a new quote. If you need several models or GPUs, we quote them separately.

**Audit credit.** The full audit fee is credited toward an optimization sprint booked within 30 days after the audit is delivered.

**Contact.** Reach out via [GitHub Discussions](https://github.com/erickmsoftware/erickmsoftware/discussions) or [LinkedIn](https://www.linkedin.com/in/erickmsoftware/).

**Example.** [NVFP4 KV cache on NVIDIA GB10 with vLLM and FlashInfer](https://github.com/erickmsoftware/sm121-lab/blob/main/case-studies/fp4-kv-gb10.md)
