# Apple Neural Engine Notes

Distilled findings from hands-on experiments with model execution, training loops, compiler-style graph generation, and hybrid runtime designs on Apple Silicon.

This repo is intentionally written as a research notes surface, not a source dump. It avoids undocumented interface names, entitlement details, machine-local paths, binary artifacts, and implementation details that do not need to be public to make the findings useful.

## At a Glance

- Small and mid-sized models can be much more viable on Apple Silicon's NPU than the public tooling suggests.
- Architecture fit matters more than parameter count alone.
- Hybrid runtimes are often more interesting than trying to force one backend to do everything.
- Software overhead is the real tax: layout conversion, dispatch boundaries, cache handling, and compile/setup cost.
- The best near-term targets are not giant models. They are well-matched 0.8B to 4B class models with the right structure.

## Scope

The work behind these notes explored three related questions:

1. How far can Apple Silicon's Neural Engine be pushed beyond the narrow public story around inference-only deployment?
2. Which model architectures are actually good fits for a small-SRAM NPU?
3. Where does a hybrid runtime win or lose against a well-optimized GPU stack on the same machine?

The numbers below come from experiments on an M4 Pro class machine with a 16-core Neural Engine and 32 MB SRAM.

## Main Findings

### 1. The hardware is not the bottleneck by default

The strongest repeated pattern was that the NPU itself was often fast enough. The real bottlenecks were:

- data layout conversions
- dispatch boundaries between subsystems
- orchestration overhead between kernels
- runtime choices that were fine for inference but poor for iterative or training-style workloads

This matters because it changes the framing. The question is often not "can the hardware do it?" but "can the surrounding software stop wasting its time?"

### 2. Model architecture matters more than raw parameter count

For this class of device, architecture fit is at least as important as model size.

Best fit:

- recurrent or state-space models with constant per-token state
- hybrid recurrent-plus-attention models where only a minority of layers need full attention

Acceptable fit:

- smaller pure transformers
- transformer variants with bounded or sliding-window attention

Poor fit:

- large pure transformers with growing cache cost
- mixture-of-experts systems with routing overhead and large active parameter sets

The broad ranking from best to worst fit was:

1. recurrent / state-space
2. hybrid recurrent + attention
3. bounded-window transformer
4. pure transformer
5. MoE

### 3. A simple SRAM rule of thumb is surprisingly predictive

For practical planning, a useful first-order rule was:

The largest weight matrix used by a layer should fit within the effective on-chip memory budget, or you should assume tiling and latency penalties.

That produces a useful working map:

| Tier | Practical range | Notes |
|---|---:|---|
| FP16 sweet spot | up to about 2B parameters | cleanest path, lowest complexity |
| INT8 range | around 3B to 4B | realistic next step when matrix size gets too large |
| INT4 research range | around 7B to 12B | plausible in theory, still high effort |
| Too large for this path | 27B and above | not a good target for this class of runtime |

This is not a law of nature. It is a planning heuristic that matched experiments well enough to be useful.

### Practical Model Map

| Range | Likely fit | Why |
|---|---|---|
| 0.5B to 2B | Strong | clean fp16 path, lower orchestration cost, easier iteration |
| 3B to 4B | Promising | likely needs quantization, still realistic as a local target |
| 7B to 12B | Research-only for now | possible in theory, but software and tiling costs matter a lot |
| 27B+ | Poor target | wrong scale for this class of runtime |

### 4. There are sharp runtime boundaries that are easy to miss

Shape probes exposed boundaries that are not obvious if you only think in parameter counts.

Observed on the current tensor layout path:

- very small sequence widths were unstable
- a practical floor appeared at sequence width 32
- a much larger upper bound was reachable in isolated shape tests
- program complexity also had a real ceiling before compile behavior degraded

The broader lesson is that NPU work is full of these discontinuities. Smooth scaling assumptions are dangerous.

### 5. Short-prompt hybrid prefill can be compelling, but long-prompt wins are not automatic

A hybrid runtime path that used the NPU for prompt prefill and another stack for decode turned out to be technically viable and correctness-recoverable at the boundary.

The honest performance read was narrower than the first exciting story:

- short prompts could benefit from NPU prefill
- long prompts did not automatically beat a mature GPU-backed runtime
- cold compile/setup cost was a major distortion
- the architectural advantage was more about state export and hybrid cache handling than raw speed in every case

That is still useful. It just means the win condition is more specific than "NPU beats GPU."

## Measurement Snapshots

These are representative numbers from this phase, not universal claims:

| Observation | Result |
|---|---|
| Small Qwen-family forward paths | roughly 45 tok/s class behavior in the working setup |
| Full-graph compile time | typically a few seconds, depending on model size and bucket |
| Short-prompt hybrid prefill | could beat the comparison runtime by a small but real margin |
| Long-prompt hybrid prefill | often lost once prompt length and cold compile costs were measured honestly |
| Practical small-sequence floor | sequence width 32 on the tested tensor layout path |
| Large isolated shape probes | feasible up to sequence width 65,536 in targeted tests |

The right way to read those numbers is:

- the NPU is fast enough to be interesting
- setup and orchestration often dominate the story
- isolated feasibility and end-to-end usefulness are not the same thing

### 6. Training-style workloads are possible, but the software stack has to be rebuilt around them

One of the most useful takeaways from the broader research was that training-style loops on this hardware are not blocked by some magical inference-only property of the silicon.

What blocks them in practice is everything around the silicon:

- missing tooling
- expensive format conversions
- lack of gradient-oriented runtime support
- host-side overhead dominating the actual accelerator work

Once those surrounding costs are reduced, the hardware becomes much more interesting.

## Model Families Explored

The most concrete model family explored in this phase was Qwen:

- Qwen3-0.6B
- Qwen3-4B
- Qwen3.5-0.8B
- Qwen3.5-2B
- Qwen3.5-4B
- Qwen3.5-9B

The smaller variants were the most practical for full-fidelity iteration. The larger variants were more useful as feasibility and compiler-pressure probes than as finished deployment targets.

## Architecture Ranking

This is the ranking that best matched the experiments:

| Rank | Architecture | Why it fits |
|---|---|---|
| 1 | recurrent / state-space | constant state, avoids growing cache cost |
| 2 | hybrid recurrent + attention | keeps most layers cheap while preserving some attention capacity |
| 3 | sliding-window / bounded attention transformer | better than full attention, still familiar |
| 4 | pure transformer | workable at small sizes, less attractive as context grows |
| 5 | mixture-of-experts | too much routing and active-parameter complexity |

## What Seemed Most Promising

If the goal is to build serious local-first model systems on Apple Silicon, the most promising directions from this work were:

- hybrid recurrent-plus-attention models in the 0.8B to 2B range
- quantized 3B to 4B class models once the tooling is good enough
- recurrent or state-space designs that avoid a growing attention cache
- runtime designs that separate prefill and decode strategically instead of forcing one backend to do everything

## Research Directions That Still Look Worth It

| Direction | Why it still matters |
|---|---|
| 0.8B to 2B hybrid models | most credible quality-to-complexity tradeoff |
| 3B to 4B quantized deployment | good test of whether the runtime story scales beyond toy models |
| recurrent and state-space models | best chance at escaping cache growth entirely |
| hybrid prefill/decode paths | useful when cache export and state transfer matter more than backend purity |
| training-style local loops | the most interesting long-term software problem on this hardware |

## What This Repo Does Not Include

This repo intentionally does not publish:

- undocumented interface names
- private entitlement or boot configuration details
- local paths, traces, or extracted binaries
- implementation details that would turn a research summary into a reproduction guide for sensitive internals

The goal is to preserve the useful findings while keeping the underlying experimental workspace private.

## Open Questions

The main unanswered questions from this phase are:

- how far quantized 4B-class models can be pushed before tiling penalties dominate
- whether recurrent or state-space models end up being the real long-term fit for this hardware
- how much hybrid cache handling can outperform standard prompt-cache systems in practice
- whether a clean local-first runtime can make the NPU valuable for more than just niche experiments

## Bottom Line

The Neural Engine is more interesting than the public tooling around it suggests.

The strongest result was not "everything runs fast on the NPU." It was narrower and more useful:

- architecture choice matters a lot
- software overhead matters even more than people expect
- hybrid designs are often better than all-or-nothing backend choices
- there is real room for local-first runtimes that are more ambitious than today's default deployment paths

If this repo is useful, it should be as a map: what seems real, what seems promising, and what is probably a dead end on this class of hardware.
