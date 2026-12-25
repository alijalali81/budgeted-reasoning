# Budgeted Reasoning: Allocating Inference-Time Compute Across Reasoning Problems

Test-time compute is usually evaluated with a fixed per-problem sampling budget, even when a practitioner has one finite pool of generated tokens for an entire test set. We formulate budgeted test-time compute as allocating that shared pool across problems and introduce Budgeted Swing, a gold-label-free acquisition score: the estimated probability that one more sample changes a problem's plurality winner, divided by its mean generated-token cost. On a paired replay of 8 pre-generated chains from Qwen3-0.6B in non-thinking mode for 50 GSM8K test problems and 60 deterministic procedural problems, all guided budget policies improve mean budget AUC over uniform self-consistency (swing 0.800, entropy 0.798, vote margin 0.798 vs uniform 0.787; random allocation 0.784). Swing has the best AUC on GSM8K-50 (0.684 vs 0.667) and entropy on ProceduralMath-60 (0.922 vs 0.907). At half the residual budget, swing directs 75.8% of extra samples to the 48% of GSM8K problems whose first two answers disagree, raising their accuracy from 29.2% to 45.5% (full-stream: 45.8%) while leaving initially unanimous problems unchanged. The advantages are small, benchmark-dependent, and within wide bootstrap intervals: entropy, not swing, is best on procedural problems, and adaptive consensus is comparably token-efficient. We release the simulator, model streams, and analysis artifacts as a reproducible testbed for budget-aware reasoning evaluation.

## 1. Introduction

Test-time compute has become a first-class lever for improving language-model
reasoning. Given a math problem, a model can sample several chain-of-thought
solutions and return the plurality answer (self-consistency; Wang et al.,
2022), or spend more tokens thinking before committing to an answer. In most
evaluations, however, that compute is treated as a fixed per-problem setting:
every problem receives the same number of samples or the same thinking budget.

On a real evaluation set, problems are not equally expensive to resolve. A
problem whose first two sampled answers agree may already have a stable
plurality (which is not necessarily correct); a problem whose first samples
disagree may need one more draw to break a tie. If a practitioner has a fixed
pool of generated tokens for a whole evaluation, the interesting question is
not only *how many* samples to draw, but *where to spend the next sample*.

This repository asks: **given a global generated-token budget for a test set,
can a simple, model-agnostic allocation policy improve the accuracy-per-token
frontier over uniform self-consistency and per-problem adaptive stopping?**

Our contributions are:

1. **A budgeted formulation.** We make the unit of compute an explicit global
   pool of generated completion tokens and treat the test set as a set of
   competing problems. Every policy starts from the same two-sample-per-problem
   prior and spends the remaining budget one sample at a time.
2. **A swing acquisition policy.** *Budgeted swing* scores each problem by the
   estimated probability that its next sample changes the current plurality
   winner, divided by the problem's mean generated-token cost. Probabilities use
   Dirichlet smoothing (`alpha = 0.5`) and count a lead tie as half a flip.
   The score uses only observable answers and token counts, never gold labels.
3. **Ablations and baselines in one paired simulator.** We compare swing with
   entropy, vote-margin, and random budget policies, and with single-sample,
   uniform self-consistency, and per-problem adaptive-consensus baselines. All
   methods are evaluated on the same pre-generated sample streams.
4. **A fully reproducible reference run.** One 0.6B-parameter model in
   non-thinking mode samples 8 chains for 110 problems (50 GSM8K test problems
   and 60 deterministic procedural problems). Every chain, parsed answer, token
   count, result table, and figure is committed or regenerated from the committed
   stream file by a deterministic simulator.

The contribution is methodological and empirical at a deliberately small scale.
We report where the allocation idea helps, where it does not, and why this
experiment alone should not be read as a claim about frontier models.

## 2. Background and related work

**Chain-of-thought and self-consistency.** Prompting a model to write
intermediate steps improves multi-step reasoning (Wei et al., 2022). Because a
single sampled chain can be wrong, self-consistency samples several chains and
takes a majority vote over their final answers (Wang et al., 2022). Our
uniform baseline is exactly self-consistency with `N` samples for every problem;
our budget policies redistribute those samples globally.

**Scaling test-time compute.** Small models can benefit substantially from
additional inference-time sampling, and how much to spend can matter more than
parameter count within some regimes (Snell et al., 2024; Brown et al., 2024).
Most such analyses vary a per-problem budget, however, and compare methods at
the same per-problem sample count. We focus on a different axis: allocation of
a fixed total token pool across heterogeneous problems.

**Adaptive sampling.** Adaptive-consistency methods reduce sampling by stopping
when the leading answer is sufficiently dominant (Aggarwal et al., 2023). Our
adaptive-consensus baseline follows this idea with a leader-share threshold and
a minimum-vote requirement. Such stopping rules are per-problem: they do not
know how many tokens remain globally and cannot move budget from an easy
problem to a hard one. A global budget naturally couples all problems, which is
why an allocation score is needed.

**Process supervision and thinking tokens.** Process reward models (Lightman et
al., 2023) and long chain-of-thought reasoning models (DeepSeek-AI, 2025; Qwen
Team, 2025) improve reasoning quality per sample, and recent models can spend
many tokens inside a single reasoning trace. Our budget policies are orthogonal
to these advances: any sampler that produces answer streams and token counts
can be plugged into the simulator. We chose a small, non-thinking Qwen3
checkpoint so the full reference run is inspectable and cheap to reproduce.

**Positioning.** The repository is a research testbed, not a new foundation
model. Its intended value is an explicit problem formulation, a simple
acquisition rule with a clear probabilistic interpretation, a paired evaluation
that isolates allocation from sampling randomness, and a transparent audit trail
including negative results.

## 3. Problem formulation and policies

### 3.1 Budgeted evaluation over sample streams

Let a benchmark contain problems `i = 1..N`. For each problem, `K = 8` chains
are sampled once from the model. Sample `j` of problem `i` has a parsed answer
`a_ij` (canonical numeric string or unparseable), a gold answer `g_i`, and a
generated-token cost `c_ij`. An answer stream is the ordered list of samples for
a problem.

Every global budget policy starts by giving each problem its first `m = 2`
samples. This shared prior costs

`B = sum_i (c_i1 + c_i2)` tokens

and produces the same starting predictions for all policy comparisons. The
remaining stream has cost `C = sum_i sum_{j=3..K} c_ij`. A budget fraction
`f in [0, 1]` gives the policy a hard limit

`L(f) = B + f * C`.

In the continuous sweep we use 21 evenly spaced fractions `f = 0.00, 0.05,
..., 1.00`; the comparison table highlights `f in {0.00, 0.25, 0.50, 0.75,
1.00}`.

At any step, each problem has received a prefix of its stream. Its prediction
is the plurality vote over valid answers in that prefix, with ties resolved in
favor of the answer whose first occurrence is earliest in the stream. The
policy may consume the next sample of any problem if it fits in the remaining
budget. It stops when no eligible next sample is affordable or every stream is
exhausted. The spent token count never exceeds the limit.

### 3.2 Answer extraction and canonicalization

Gold answers and sampled answers are compared after canonicalization:
currency symbols, commas, trailing decimals, and LaTeX fractions are converted
to a reduced rational rendered as an integer, terminating decimal, or reduced
fraction. For each completion, extraction checks in priority order:

1. the last brace-balanced `\boxed{...}` expression;
2. the last explicit `The final answer is ...` / `answer is ...` / `answer: ...`
   marker;
3. the last number in the completion as a fallback.

A boxed or marked span with no digit (for example an echoed `<number>`
placeholder) is treated as unparseable and does not fall back to an earlier
number. Unparseable samples still consume their generated tokens and are
ignored by the vote.

### 3.3 Acquisition functions

Each acquisition function assigns a score `s_i >= 0` to spending one more
sample on problem `i`. Scores are normalized by the problem's mean generated
tokens per observed sample so that policies compare expected gain per token. Let
`n_a` be the count of valid answer `a`, `V = sum_a n_a` the number of valid
answers, `U` the number of distinct valid answers, and `alpha = 0.5`. Let the
current leader `l` be the plurality answer with earliest-first tie-breaking.

**Budgeted swing (ours).** Smooth the answer distribution with a Dirichlet
pseudo-count `alpha` for every observed answer plus one pseudo-count for a
possible unseen answer:

`p(a) = (n_a + alpha) / (V + alpha (U + 1))`

for each observed answer, and `p_unseen = alpha / (V + alpha (U + 1))` for an
unseen answer. The swing probability is

`q_i = sum_{a != l} p(a) * [ 1 if n_a + 1 > n_l ; 0.5 if n_a + 1 = n_l ; 0 otherwise ]`

and the score is `s_i = q_i / mean_tokens_i`. The half weight reflects that a
runner-up vote which ties the leader creates an unresolved race rather than a
strict flip; a one-vote leader cannot be overtaken by one draw. Intuitively,
swing is high exactly when the current race is close enough for one sample to
matter, and it is zero when the leader has a lead of three or more votes (with
one sample left to draw, no other answer can catch up). If `V = 0`, the score
is `1 / mean_tokens_i`.

**Budgeted entropy.** With the same smoothed distribution, the score is
`(-sum_a p(a) log p(a) - p_unseen log p_unseen) / mean_tokens_i`. Entropy is
high when answer mass is spread out, including when some mass sits on an
unseen-answer bucket, but it does not directly ask whether the plurality winner
can change. If `V = 0`, the score is `1 / mean_tokens_i`.

**Budgeted margin.** Using raw counts, the score is
`(1 - (n_(1) - n_(2)) / V) / mean_tokens_i`, where `n_(1) >= n_(2)` are the two
largest counts and `n_(2) = 0` when only one answer has been observed. A tie
has margin score 1; a unanimous stream has score 0.

**Budgeted random.** A seeded uniform choice among problems whose next sample is
affordable. This ablation keeps the global-budget mechanics but removes the
acquisition signal; comparing swing with random tells us whether the specific
score matters at all.

**Feasibility handling.** For a deterministic score policy, the eligible problem
with the highest score per token is chosen among problems whose next sample
fits in the remaining budget. If the highest-scoring next sample is too
expensive for some remaining budget, it is skipped temporarily and the next
affordable problem is considered. The policy does not modify the stream in any
way other than advancing a problem's prefix.

### 3.4 Baselines

- **Single sample** (`N = 1`): each problem gets its first sample, and that
  sample's parsed answer is the prediction.
- **Uniform self-consistency** (`N = 1..K`): each problem receives the same
  number of samples; the `N = 2` point is the shared prior for the budget
  policies, and `N = K` is the full-budget ceiling.
- **Adaptive consensus**: each problem is sampled sequentially until its
  leading answer has at least `m in {2, 3}` valid votes and at least a share
  `tau in {0.60, 0.75, 0.90, 1.00}` of valid votes, or until its stream is
  exhausted. This is a per-problem token-saving baseline with no global budget.
  Eight fixed configurations are reported without tuning on the evaluation data.

### 3.5 Evaluation protocol

For each benchmark, we report:

- mean exact-match accuracy across problems at each token budget, with a 95%
  percentile interval from 1,000 bootstrap resamples of problems;
- the spread (`shuffle_sd`) of accuracy across 25 independent permutations of
  each problem's samples after the first two, which preserves the shared prior
  but exposes sensitivity to the arbitrary order in which additional samples
  become available;
- the **budget AUC**: trapezoidal area under accuracy as a function of allowed
  budget fraction `f` from 0 to 1. For a budget policy this integrates its
  accuracy at the 21 budget limits; the uniform baseline is integrated over its
  achieved-token fractions for `N = 2..K` after the same min-max normalization
  between `B` and `B + C`. Because a global policy can leave tokens unspent,
  its AUC is conservative relative to its achieved-token curve in the figure.
  The AUC is a descriptive summary in `[0, 1]`, not a significance test;
- the **allocation diagnostic** at `f = 0.50` for the budget policy with the
  highest AUC on that benchmark. Problems are grouped by whether the first two
  samples agree on a valid answer (`unanimous`) or not (`contested`). We compare
  each group's share of problems, share of extra samples (beyond two), base
  accuracy under the shared prior, and accuracy after half-budget allocation.

### 3.6 Reference experiment

The committed run uses `Qwen/Qwen3-0.6B` in non-thinking mode
(`enable_thinking=false`) with the prompt `math-cot-boxed-v1`: a concise
solution ending in `\boxed{<answer>}`. Sampling uses temperature 0.7, top-p
0.8, top-k 20, at most 384 new tokens per completion, seed 2026, and 8 samples
per problem. Sampling ran through the MLX backend on Apple M3 GPU; the same
interface supports a Hugging Face backend. Generation is per-problem with a
recorded seed and an append-only resumable JSONL log. Analysis uses 25 stream
permutations, 1,000 bootstrap resamples, and analysis seed 2026.

The two benchmarks are complementary: ProceduralMath-60 is freshly generated
from six templates with computed answers (contamination-resistant but
synthetic), while GSM8K-50 is a fixed 50-problem subset of the human-written
GSM8K test split. `docs/benchmark_card.md` documents both sets, including
selection, licensing, and known weaknesses.

## 4. Reference run and descriptive statistics

The reference sampling run produced 880 completions (110 problems times 8
samples) and 187,516 generated completion tokens. The shared two-sample prior
cost 46,885 tokens (25.0% of the full pool): 22,930 for GSM8K-50 and 25,109 for
ProceduralMath-60. Table 1 summarizes the raw streams; all percentages are over
samples except the agreement column, which is over problems.

**Table 1.** Reference stream statistics.

| Benchmark | Problems | Samples | Valid parse | Hit 384-token cap | Mean tokens/sample | First-two unanimous | Single | 2-sample vote | 8-sample vote | Pass@8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K-50 | 50 | 400 | 99.5% | 4.5% | 220 | 52.0% | 62.0% | 62.0% | 70.0% | 78.0% |
| ProceduralMath-60 | 60 | 480 | 100.0% | 7.7% | 207 | 83.3% | 85.0% | 85.0% | 91.7% | 100.0% |

Two GSM8K samples were unparseable (0.5% of 400); both had been truncated at
the 384-token cap without a usable boxed or marked answer (`gsm8k-0702`, sample
index 7, and `gsm8k-1244`, sample index 5). All 480 procedural samples were
parseable even though 37 of them (7.7%) hit the cap, because an extractable
answer appeared before truncation. The first two samples agreed on a valid answer for 52% of
GSM8K problems and 83% of procedural problems.

Agreement is not correctness. Two of the 26 initially unanimous GSM8K problems
(`gsm8k-0922` and `gsm8k-0965`) and two of the 50 initially unanimous
procedural problems (`proc-linear-01` and `proc-linear-03`) had a wrong
two-sample plurality. Adding the remaining six samples is also not monotone:
full-stream voting fixed four GSM8K problems that the two-sample vote got wrong
and broke none, whereas on procedural problems it fixed six and broke two
(`proc-rate-04` and `proc-remainder-08`). The per-problem table
`results/qwen3-0.6b/per_problem.csv` records each transition.

## 5. Results

### 5.1 Budget curves and AUC

Figure 1 plots exact-match accuracy against total generated tokens for both
benchmarks; the 21-point curves for every method are in
`results/qwen3-0.6b/curves.csv`. At `f = 0.00` every budget policy starts at
the shared two-sample prior: 62.0% on GSM8K-50 and 85.0% on ProceduralMath-60.
At `f = 1.00` every policy has consumed the full stream and reaches the
eight-sample vote: 70.0% and 91.7%, respectively.

**Table 2.** Budget AUC (trapezoidal area under accuracy vs budget fraction
from 0 to 1). Uniform uses achieved-token fractions for `N = 2..8`; budget
policies use their allowed budget limits. AUC summarizes each curve
descriptively and is not a significance test.

| Benchmark | Uniform | Swing | Entropy | Margin | Random | Best budget policy |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| GSM8K-50 | 0.6672 | **0.6844** | 0.6750 | 0.6819 | 0.6650 | swing |
| ProceduralMath-60 | 0.9065 | 0.9151 | **0.9218** | 0.9140 | 0.9020 | entropy |
| Unweighted mean | 0.7868 | **0.7998** | 0.7984 | 0.7980 | 0.7835 | swing |

**GSM8K-50.** Uniform self-consistency rises from 62.0% at `N = 1` and `N = 2`
to 70.0% at `N = 8`, with a dip at `N = 5` (65.3%); Pass@8 is 78.0%. Swing has
the highest budget AUC (0.6844 vs 0.6672 for uniform and 0.6650 for random). At
`f = 0.25` (39,214 allowed tokens) swing and margin reach 67.8% for about 39.2k
tokens, compared with 64.9% for uniform `N = 3` at 33.8k tokens. At `f = 0.50`
(55,498 allowed tokens) swing attains 69.8% for 55.5k tokens; at essentially the
same cost uniform `N = 5` scores 65.3%, and uniform needs `N = 7` (77.2k) for
69.6% and `N = 8` (88.1k) for 70.0%. Swing's curve is flat between `f = 0.50`
and `f = 0.75`. With 50 problems one problem is 2.0 percentage points, and the
95% bootstrap interval at `f = 0.50` is 55.8-82.0%, overlapping the uniform and
other-policy intervals at that budget.

**ProceduralMath-60.** Uniform rises from 85.0% at `N = 1` and `N = 2` to 91.4%
at `N = 4` and 92.0% at `N = 6`, then falls to 91.7% at `N = 8`; Pass@8 is
100%. Entropy has the highest budget AUC (0.9218, vs 0.9151 for swing, 0.9140
for margin, 0.9065 for uniform, and 0.9020 for random). At `f = 0.25` (43,694
allowed tokens) entropy reaches 93.0% for 43.7k tokens, above uniform `N = 4`
(91.4% at 49.8k) and full-stream uniform (91.7% at 99.5k). At `f = 0.50`
(62,280 allowed tokens) entropy is 93.3% for 62.2k tokens, ahead of swing
(92.1%), margin (91.7%), and uniform `N = 5` (91.5% at 62.3k; 91.7% at `N = 8`).
Here one problem is 1.67 points, so the entropy advantage corresponds to roughly
one problem, and its 95% interval at `f = 0.50` is 86.7-98.3%. Swing is second
in AUC but is not the best policy on this benchmark.

**Table 3.** Accuracy and mean generated tokens (thousands) at the two
intermediate budgets, with the nearest-cost uniform baseline.

| Benchmark | Budget | Swing | Entropy | Margin | Random | Uniform nearest N |
| --- | ---: | --- | --- | --- | --- | --- |
| GSM8K-50 | 25% | 67.8 (39.2k) | 64.2 (39.2k) | 67.8 (39.2k) | 64.8 (39.2k) | 64.9 (N=3, 33.8k) |
| GSM8K-50 | 50% | 69.8 (55.5k) | 68.3 (55.5k) | 70.0 (55.5k) | 66.9 (55.5k) | 65.3 (N=5, 55.5k) |
| ProceduralMath-60 | 25% | 91.7 (43.7k) | 93.0 (43.7k) | 91.7 (43.7k) | 89.1 (43.7k) | 88.7 (N=3, 37.5k) |
| ProceduralMath-60 | 50% | 92.1 (62.3k) | 93.3 (62.2k) | 91.7 (62.3k) | 91.1 (62.2k) | 91.5 (N=5, 62.3k) |

**Aggregate and sensitivity.** Averaging the two benchmark AUCs gives swing
0.7998, entropy 0.7984, margin 0.7980, uniform 0.7868, and random 0.7835. The
gap between swing and entropy is 0.0014, and the per-benchmark winner flips.
Across the 25 permutations of samples after the first two, the maximum
policy-level standard deviation of accuracy at any budget was 3.0 points on
GSM8K-50 (random at `f = 0.70`) and 2.1 points on ProceduralMath-60 (random at
`f = 0.80`); swing's own maxima were 2.7 and 1.5 points. Bootstrap intervals
are much wider than these permutation spreads, so the ranking differences
should be treated as descriptive and underpowered rather than established.

### 5.2 Where the extra samples go

Table 4 shows the allocation diagnostic at `f = 0.50` for each benchmark's
highest-AUC budget policy. Problems are grouped by whether their first two
samples agree on a valid answer.

**Table 4.** Half-budget allocation by first-two agreement (best budget policy
per benchmark). "Extra share" is the share of samples beyond the two-sample
prior; "Full-stream" is the eight-sample vote for comparison.

| Benchmark (policy) | First two | Problems | Extra share | Base acc | 50% acc | Full-stream acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K-50 (swing) | unanimous | 26 | 24.2% | 92.3% | 92.3% | 92.3% |
| GSM8K-50 (swing) | contested | 24 | 75.8% | 29.2% | 45.5% | 45.8% |
| ProceduralMath-60 (entropy) | unanimous | 50 | 69.4% | 96.0% | 98.0% | 96.0% |
| ProceduralMath-60 (entropy) | contested | 10 | 30.6% | 30.0% | 70.0% | 70.0% |

On GSM8K-50, swing behaves as intended: it sends 75.8% of extra samples to the
48% of problems whose first two answers disagree, raises contested accuracy
from 29.2% to 45.5% (+16.3 points), and leaves unanimous accuracy unchanged at
92.3%. The half-budget result captures nearly all of the full-stream contested
gain (45.8%) with half the residual budget; the two wrong-unanimous problems
remain wrong under every prefix. This is the clearest positive evidence for
the swing acquisition rule in this experiment.

On ProceduralMath-60, entropy sends 69.4% of extra samples to the 83.3% of
problems that are initially unanimous and only 30.6% to the 16.7% contested
group. Contested accuracy still rises from 30.0% to 70.0% (+40 points, four
problems, matching the full-stream outcome), while unanimous accuracy rises
from 96.0% to 98.0% at half budget and then returns to 96.0% for the full
stream (the eight-sample vote breaks one initially correct unanimous problem).
The broad allocation is a consequence of smoothing: with `V = 2`, `U = 1`, and
`alpha = 0.5`, a unanimous prefix still has `p_leader = 2.5 / 3 = 0.833` and
`p_unseen = 0.5 / 3 = 0.167`, so its smoothed entropy is nonzero
(about 0.45 nats) and it receives samples whenever contested problems are
costlier. Entropy is therefore less targeted than swing, yet on this small set
it still captures the contested gain and is the better policy by AUC.

### 5.3 Adaptive-consensus comparisons

**Table 5.** Adaptive consensus (eight fixed configurations): highest-accuracy
and lowest-token configurations per benchmark (accuracy ties broken toward
fewer tokens). Tokens are mean generated completion tokens over the test set;
uniform `N = 8` is the full-stream reference.

| Benchmark | Best-acc config | Accuracy | Tokens | Lowest-token config | Accuracy | Tokens | Uniform N=8 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| GSM8K-50 | `tau=0.75, m=2` | 70.0% | 49,931 | `tau=0.60, m=2` | 67.7% | 40,147 | 70.0% (88,065) |
| ProceduralMath-60 | `tau=0.60, m=3` | 92.2% | 49,652 | `tau=0.60, m=2` | 91.6% | 30,687 | 91.7% (99,451) |

Adaptive consensus is a strong baseline. On GSM8K-50, `tau=0.75, m=2` matches
the full-budget 70.0% while using 49.9k tokens (56.7% of uniform `N = 8`);
the cheapest configuration uses 40.1k tokens for 67.7%, essentially matching
swing at `f = 0.25` (67.8% for 39.2k). Swing's `f = 0.50` point (69.8% for
55.5k) is slightly less token-efficient than the best adaptive configuration.
On ProceduralMath-60, adaptive's best accuracy is 92.2% at 49.7k tokens, and
its cheapest configuration reaches 91.6% at 30.7k tokens (30.9% of uniform
`N = 8`) within 0.1 points of full-stream uniform. The entropy budget policy
is stronger than adaptive on this benchmark near these costs: it reaches 93.0%
at 43.7k (`f = 0.25`) and 93.3% at 62.2k (`f = 0.50`). Swing at `f = 0.50`
(92.1% at 62.3k) trails the best adaptive accuracy at lower cost. Across all
eight fixed configurations, accuracy ranges only from 67.7% to 70.0% on GSM8K
and 91.6% to 92.2% on ProceduralMath, while token use ranges from 40.1k to
65.0k and 30.7k to 62.1k. Because these configurations were not tuned and are
reported on the same problems, the comparison is descriptive; adaptive stopping
and global budget allocation are complementary rather than resolved here.

## 6. Discussion

The evidence supports a narrow, practical claim: when a test-set token pool is
fixed, observable answer counts and per-problem token costs are enough to
allocate additional samples better than random, and the allocation curves are
competitive with uniform self-consistency and adaptive stopping. On GSM8K-50
the swing score does what it was designed to do: it concentrates extra samples
on initially contested problems, captures almost all of their full-stream
accuracy gain at half the residual budget, and leaves initially unanimous
problems untouched. If one has a fixed pool and a stream structure like
GSM8K-50, swing is a reasonable simple default.

The experiment does not support the stronger claim that swing is a universal
winner. On ProceduralMath-60 entropy has the higher AUC and, at the 25% and
50% budgets, higher accuracy; its advantage corresponds to roughly one problem
and its allocation is less targeted. On GSM8K-50 the margin policy is nearly
indistinguishable from swing in AUC (0.6819 vs 0.6844), and at `f = 0.50`
margin and swing are separated by 0.2 points. The overall mean-AUC edge over
entropy is 0.0014 on two benchmarks. The right reading is that the choice of
acquisition score is benchmark-dependent and that none of these answer-count
heuristics is clearly dominant at this sample size.

Adaptive consensus is at least as token-efficient as swing on GSM8K-50 and
more token-efficient than swing on ProceduralMath-60, while entropy is the
budget policy that beats adaptive there. This suggests a useful hybrid: apply
per-problem consensus stopping to save tokens on easy problems, and use a
global budget allocation rule to redistribute the saved tokens to unresolved
problems. Combining the two would require a sequential implementation outside
this paired-replay testbed and is a natural next experiment.

The scope of allocation gains is bounded by the sampled streams. A policy can
only select prefixes of the eight pre-generated chains, so it cannot fix a
problem when no prefix among those chains yields the gold answer. Pass@8 is
78.0% on GSM8K-50 while the eight-sample vote is 70.0%, and any prefix-voting
policy is constrained by the same pool. On GSM8K-50 the two wrong-unanimous
problems are never corrected, and at full budget 13 of 24 initially contested
problems still have the wrong eight-sample plurality. On ProceduralMath-60 the
full stream fixes six problems and breaks two: among the ten initially
contested problems five are fixed and one becomes wrong (net +4, from 3 to 7
correct), while among the 50 unanimous problems one wrong problem is fixed and
one correct problem is broken. Answer-count scores have no signal for
confidently wrong consensus; calibrated verifiers, process rewards, or
correctness-aware stopping would be needed to target those cases.

Finally, the experiment is deliberately small: one 0.6B model, one mode, one
prompt, one sampling seed, and 110 problems. The 95% confidence intervals are
roughly 25-30 points wide on GSM8K-50 and 12-15 points wide on
ProceduralMath-60, while policy gaps are typically a few points or one to two
problems. The release is therefore best used as a transparent testbed and
worked example: it defines the budgeted evaluation, provides a paired and
deterministic simulator, and records where the simple acquisition idea helps,
where it ties, and where it loses.

## 7. Limitations and threats to validity

We separate what the experiment can support from what it cannot.

1. **One model, one mode, one prompt, one seed.** All conclusions are about
   Qwen3-0.6B, non-thinking mode, the `math-cot-boxed-v1` prompt, and one
   sampling run. A larger model, a thinking-mode model, or a different prompt
   may have different answer-stream structure and therefore different
   allocation behavior. We did not measure run-to-run sampling variance beyond
   the 25 within-stream permutations.
2. **Small evaluation sets.** Fifty GSM8K problems and sixty simple procedural
   problems yield wide confidence intervals (roughly +/-10 percentage points or
   more on accuracy). Null or unstable differences at intermediate budgets
   should not be over-interpreted, and "best policy" is selected on the same
   problems used to report its diagnostics.
3. **Simulation from a finite pool.** Policies allocate only the eight
   pre-generated samples per problem, with a fixed two-sample prior. A real
   system that generates samples lazily would incur sequential decoding cost
   and might stop earlier or sample a ninth chain. The paired design removes
   sampling noise from policy comparisons, but the "always exactly 8 available"
   model is an idealization.
4. **No correctness-aware acquisition.** Swing, entropy, and margin use only the
   observed answer counts and token costs. They cannot tell whether a stable
   consensus is right or wrong; they may spend budget on a confident wrong
   unanimity and ignore a silently difficult problem. Process verifiers or
   calibrated confidence could improve allocation, but that is outside this
   testbed.
5. **Token cost is not compute.** Generated tokens are an auditable proxy for
   test-time compute but ignore FLOPs differences from batching, sequence
   length, and hardware. All policies use the same model, so comparisons are
   internally consistent but not universal time or energy claims.
6. **Answer parsing.** Scoring targets a single numeric answer. Boxed,
   marked, or last-number fallback extraction can mis-score chains whose final
   answer is expressed unusually or whose reasoning mentions a later unrelated
   number. The benchmark card records the extraction rules, and per-problem
   validity counts make parsing failures visible. Multi-part or proof-style
   answers are out of scope.
7. **Benchmark contamination and synthetic bias.** GSM8K is public and may be
   partly memorized by the model; our 50-problem subset is stratified by
   annotation count rather than uniformly sampled, so absolute accuracy is not
   a full-test GSM8K number. ProceduralMath is template-based and simpler than
   natural math, and its level labels are generator branches rather than
   validated difficulty ratings.
8. **AUC and diagnostic choices.** The budget AUC uses allowed budget limits
   for global policies and achieved tokens for uniform self-consistency. Other
   definitions (for example achieved-token AUC for every method) could rank
   policies differently. The diagnostic groups are coarse summaries of the
   first two samples, and `unanimous` does not mean correct. Adaptive consensus
   configurations were fixed rather than tuned. These choices were made before
   inspecting the reference results; we nonetheless treat all rankings as
   descriptive.

## 8. Reproducibility and artifact map

The full environment, commands, runtime notes, and audit trail are in
`docs/reproducibility.md`. In brief:

- `benchmarks/procedural_math_v1.jsonl` is regenerated bit-for-bit by the
  deterministic generator and checked in CI.
- `benchmarks/gsm8k_subset_50.jsonl` is rebuilt from the upstream GSM8K test
  split by `scripts/build_gsm8k_subset.py` with seed 2026.
- `results/qwen3-0.6b/streams.jsonl` stores each sampled chain, parsed answer,
  correctness flag, token count, terminal reason, generation fingerprint, and
  the run metadata.
- `results/qwen3-0.6b/summary.json`, `curves.csv`, `table_budget.csv`, and
  `per_problem.csv` are deterministic outputs of `budgeted-reasoning analyze`
  on that stream file; `scripts/summarize_results.py` prints the Markdown
  tables from those artifacts.
- `results/qwen3-0.6b/run_metadata.json` and `generate.log` record the
  generation fingerprint, library versions, totals, and progress of the
  sampling run.
- `figures/budget_accuracy.png` and `figures/allocation_behavior.png` are
  regenerated by the same command from the summary.
- The unit test suite covers answer extraction and voting, benchmark
  generation, stream schema validation, every policy and baseline, evaluation
  invariants, plotting, generation metadata/resume logic, and the CLI. CI runs
  the tests on Python 3.10-3.12, checks procedural benchmark determinism, and
  validates the committed stream file.

## 9. Conclusion

## 9. Conclusion

We formulated budgeted test-time compute as a resource-allocation problem over
a whole evaluation set and introduced Budgeted Swing, a label-free acquisition
score based on the estimated probability that the next sample changes the
plurality winner per generated token. In a fully reproducible reference run
with Qwen3-0.6B on 110 math problems, guided budget policies modestly improved
mean budget AUC over uniform self-consistency, and swing produced the clearest
mechanistic result: on GSM8K-50 it directed three quarters of extra samples to
initially contested problems and recovered nearly all of their achievable
full-stream gain at half the residual budget. At the same time, entropy was
the best budget policy on ProceduralMath-60, adaptive consensus was comparably
or more token-efficient, and all differences were small relative to bootstrap
uncertainty and problem-level granularity. The main contribution is a concrete
formulation, a reproducible paired simulator, and an honest audit trail showing
both the promise and the limits of simple allocation heuristics.

## References

- Aggarwal, P., Madaan, A., Anand, A., Potharaju, S. P., Mishra, S.,
  Zhou, P., Gupta, M., Rajagopal, D., Kappagantula, S., Yang, Y., & Mausam.
  (2023). *Let's Sample Step by Step: Adaptive-Consistency for Efficient
  Reasoning with LLMs.* arXiv:2305.11860.
- Brown, B., Juravsky, J., Ehrlich, R., Clark, R., Le, Q. V., Ré, C., &
  Mirhoseini, A. (2024). *Large Language Monkeys: Scaling Inference Compute
  with Repeated Sampling.* arXiv:2407.21787.
- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L.,
  Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., & Schulman, J.
  (2021). *Training Verifiers to Solve Math Word Problems.* arXiv:2110.14168.
- DeepSeek-AI. (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs
  via Reinforcement Learning.* arXiv:2501.12948.
- Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., Leike,
  J., Schulman, J., Sutskever, I., & Cobbe, K. (2023). *Let's Verify Step by
  Step.* arXiv:2305.20050.
- Qwen Team. (2025). *Qwen3 Technical Report.* arXiv:2505.09388.
- Snell, C., Lee, J., Xu, K., & Kumar, A. (2024). *Scaling LLM Test-Time Compute
  Optimally Can Be More Effective Than Scaling Model Parameters.*
  arXiv:2408.03314.
- Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A.,
  & Zhou, D. (2022). *Self-Consistency Improves Chain of Thought Reasoning in
  Language Models.* arXiv:2203.11171.
- Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E.,
  Le, Q., & Zhou, D. (2022). *Chain-of-Thought Prompting Elicits Reasoning in
  Large Language Models.* arXiv:2201.11903.
