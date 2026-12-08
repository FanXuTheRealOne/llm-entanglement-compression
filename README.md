# Compressing a Language Model with Quantum-Style Rotations

Original project title: *Measuring the Entanglement of a Language Model, and Compressing With It*.

CS 810 final research project (quantum computing course), Stevens Institute of Technology, Fall 2026.
Author: Fan Xu

**Question.** Entanglement entropy tells physicists which quantum states can be compressed into a tensor network.
Can the same number tell us where a language model can be compressed, and does the tensor-network format (MPO)
beat ordinary truncated SVD when both store the same number of parameters?

**Setup.** SmolLM2-135M, pretrained weights only. No training, no fine-tuning, no quantum hardware.
Every experiment is linear algebra on the 210 linear weight matrices and runs on a laptop (Apple M4, 16 GB) in about an hour.

## Main result: rotation gates around an MPO

This part follows Aizpurua et al. ([arXiv:2410.17397](https://arxiv.org/abs/2410.17397)), who rewrite a weight matrix as
*quantum circuit · MPO · quantum circuit*. The circuits are rotations (orthogonal matrices). On a laptop they are
stored as ordinary matrices; on a quantum computer they would be variational circuits (VQC).

```
input vector → [ V: rotate ] → [ small MPO ] → [ U: rotate ] → output vector
```

Two experiments, both on the original pretrained SmolLM2-135M with no training.

### Experiment A: the paper's setting (gates are not counted)

Full-size gates, as in the paper's largest configuration. Only the middle MPO counts as classical memory, and it is cut
to bond dimension 1. One matrix of layer 10 is replaced at a time. Perplexity change is relative to the original model
(17.34 on 100 WikiText-2 test windows).

| Matrix | Numbers in W | Left in the middle MPO | Error, no gates | Error, with gates | Perplexity, no gates | Perplexity, with gates |
|---|---|---|---|---|---|---|
| q_proj | 331,776 | 129 | 100.0% | 1.6% | +6.66% | +0.03% |
| k_proj | 110,592 | 75 | 99.9% | 3.6% | +6.62% | +0.15% |
| v_proj | 110,592 | 75 | 99.9% | 1.4% | +6.45% | 0.00% |
| o_proj | 331,776 | 129 | 100.0% | 1.5% | +6.47% | 0.00% |
| gate_proj | 884,736 | 172 | 100.0% | 3.4% | +20.00% | +0.23% |
| up_proj | 884,736 | 172 | 100.0% | 1.2% | +20.38% | +0.02% |
| down_proj | 884,736 | 172 | 100.0% | 4.9% | +21.30% | +0.24% |

Several matrices at once:

| Replaced | Numbers in W | Left in the middle | Perplexity, no gates | Perplexity, with gates |
|---|---|---|---|---|
| All 7 matrices of layer 10 | 3,538,944 | 924 | 22.09 | 17.46 |
| All 210 matrices | 106,168,320 | 27,720 | about 10^41 | 133.0 [120.7, 147.1] |

What this shows:

- The paper's effect holds on the original model. With gates, one matrix keeps 75 to 172 classical numbers and perplexity
  changes by at most 0.24%. Without gates the same cut costs 6% to 21%. (The paper reports +0.26% vs. +9.7% for one
  attention matrix of a compressed, retrained SmolLM2.)
- The numbers did not disappear. For layer-10 k_proj the matrix has 110,592 numbers, the middle has 75, and the two
  gates have 183,936 rotation angles. With free full-size rotations the construction is an SVD whose singular values are
  replaced by a product-form fit: the rotations carry the singular vectors.
- One matrix is nearly free; the whole model is not. Replacing all 210 matrices at once raises perplexity from
  17.3 to 133, although the mean reconstruction error per matrix is only 2.7%.

So the saving in classical memory is real only if something other than classical memory runs the gates.
That is the role the paper proposes for a quantum computer.

### Experiment B: the extension (gates are counted)

No quantum computer: the gates are stored. They are smaller here (they act on the first three MPO sites) and are
trained by gradient descent; every rotation angle is counted, d(d−1)/2 for a d × d gate. SVD, plain MPO and
gates + MPO get the same total stored size. A sample of 14 matrices is used (all matrices of layers 10 and 20).

Perplexity with all 14 sampled matrices replaced (original 17.10 on 40 test windows):

| Stored size | SVD | MPO | Gates + MPO | Gates + MPO vs. SVD, log ratio [95%] |
|---|---|---|---|---|
| 90% | **21.14** | 23.27 | 22.17 | +0.047 [0.023, 0.067] |
| 75% | **21.78** | 26.16 | 23.55 | +0.078 [0.064, 0.093] |
| 50% | **23.44** | 32.53 | 27.79 | +0.170 [0.152, 0.188] |

One matrix of layer 10 replaced at a time, 50% stored size (reconstruction error / perplexity; best in bold):

| Matrix | SVD | MPO | Gates + MPO |
|---|---|---|---|
| q_proj | **0.485** / **17.21** | 0.630 / 17.45 | 0.532 / 17.38 |
| k_proj | 0.546 / **17.17** | 0.617 / 17.48 | **0.500** / 17.24 |
| v_proj | 0.641 / **17.35** | 0.619 / 18.08 | **0.504** / 18.00 |
| o_proj | **0.536** / **17.22** | 0.618 / 17.33 | 0.543 / 17.25 |
| gate_proj | 0.570 / 18.34 | 0.615 / 17.80 | **0.534** / **17.65** |
| up_proj | 0.601 / 19.57 | 0.617 / **18.50** | **0.536** / 18.55 |
| down_proj | 0.592 / **18.28** | 0.616 / 18.58 | **0.534** / 19.28 |

What this shows:

- With the 14 matrices replaced, the gates improve the MPO at every size, in both mean error and perplexity.
- Counted fairly, gates + MPO does not beat SVD on model quality: with the 14 matrices replaced, SVD has the lowest
  perplexity at every size, and the gap is statistically clear.
- Reconstruction error and perplexity disagree. Gates + MPO has the lowest error on 5 of 7 layer-10 matrices but the
  beats SVD on perplexity on only 2 (gate_proj and up_proj), and on down_proj it is worse than both.

**Conclusion.** The sandwich is not a classical compression method. It reproduces the paper's result when the gates are
free, and loses to SVD when they are paid for. Its value depends on running the gates somewhere cheaper than classical
memory, which is what future quantum hardware would have to provide.

Limits: one small model, no fine-tuning, 14 sampled matrices in Experiment B, 40 to 100 evaluation windows, and gates
simulated as ordinary matrices (full-size in A, three-site in B) rather than circuits a real device could run.

The rest of this README covers the earlier part of the project: measuring entanglement and using entropy to allocate a
compression budget.

## Earlier experiments: short answer

| | Question | Result |
|---|---|---|
| Q1 | What does the entanglement of the weights look like? | Every matrix is close to maximally entangled. On the MPO cut, trained weights differ from a row/column-shuffled copy of themselves by only 0.006 on average. The real variation is in the ordinary singular-value spectrum. |
| | MPO vs. SVD at equal stored size | SVD has lower reconstruction error on about 97% of matrices. |
| Q2 | Does low entropy mean easy to compress? | Within one matrix type, yes: Rényi entropies with α ≤ 1 rank truncation error almost perfectly (Spearman ρ ≈ 0.98). α = ∞ does not. Across matrix shapes it does not hold. |
| Q3 | At a fixed total size, is an entropy-guided budget better than a uniform one? | Yes, by a large margin: perplexity 103 → 29.8 at 92% of model size, and 350 → 95 at 80% (activation-aware SVD; original model 17.3). The entropy doing the work is the plain SVD one. MPO loses to SVD under every non-uniform budget. |
| | Disentangling first | Free reorderings and rotations do nothing. Learned orthogonal gates around the MPO, counted in the stored size, beat SVD on 4 of 6 test matrices. Reconstruction error only. |
| | Goal: 20% smaller, within 5% perplexity | Not reached. Best perplexity at 20% smaller is 95, against 17.3. This needs fine-tuning. |

So the idea of using entropy to decide *where* to compress works well.
The tensor-network format for *how* to compress does not help on these weights, with one partial exception (the gates).

## Background in one minute

- A weight matrix with shape (m, n) is reshaped into a chain of small indices by writing the row and column
  indices in mixed radix (576 = 3·3·2⁶, with the attention-head index in the leading digits).
- Cut the chain in two. The singular values across the cut, squared and normalized, form a probability distribution.
  Its entropy S is the "entanglement" at that cut. S / S_max is between 0 and 1.
- The cut "all row digits | all column digits" is the ordinary SVD of the matrix. Interleaving row and column
  digits gives the layout a matrix product operator (MPO) uses.
- An MPO stores the matrix as a chain of small tensors. Low entanglement at every cut means small bonds and few parameters.
- A random matrix is close to maximally entangled. If trained weights are clearly below random *on the MPO cuts*,
  an MPO should compress them well. That is the hypothesis being tested.

Starting point: Aizpurua et al., [arXiv:2410.17397](https://arxiv.org/abs/2410.17397), who disentangle and compress
a single matrix. This project covers all 210 matrices, counts every stored parameter, and compares against SVD at equal size.

## Results

### Q1. The MPO cut sees almost no structure

Each matrix is compared with two controls: the same matrix with rows and columns randomly relabeled
(same singular values, index structure destroyed) and a Gaussian random matrix of the same norm.

![Entanglement under four reshapings](results_v2/figs/lean_q1_orders.png)

| Reshaping | Trained, mean S/S_max [min] | Shuffled control | Gaussian | Matrices more than 0.01 below shuffled |
|---|---|---|---|---|
| rows \| cols (ordinary SVD) | 0.914 [0.579] | 0.914 (same by definition) | 0.956 | n/a |
| interleaved, high digits first (MPO layout) | 0.932 [0.887] | 0.938 | 0.940 | 26% |
| interleaved, low digits first | 0.932 [0.891] | 0.938 | 0.940 | 23% |
| random digit order | 0.936 [0.876] | 0.943 | 0.946 | 28% |

The spread is in the ordinary SVD cut. By role: q 0.83, o 0.87, k 0.89, gate 0.94, down 0.95, v 0.96, up 0.96.
The lowest are layer-0 q_proj (0.58) and k_proj (0.63). On the MPO cut the gap to the shuffled control is 0.006
on average and at most 0.045, concentrated in q/k/o. The conclusion is the same for every digit order tried.

![Per-layer map](results_v2/figs/lean_q1_map.png)

### MPO vs. truncated SVD at the same stored size

![MPO vs SVD](results_v2/figs/lean_a2_mpo_vs_svd.png)

Mean relative reconstruction error over all 210 matrices:

| Stored fraction | SVD | MPO, 4 sites | MPO, 2 sites | MPO, 4 sites, shuffled control | MPO (4 sites) beats SVD on |
|---|---|---|---|---|---|
| 30% | 0.673 | 0.749 | 0.734 | 0.762 | 3.8% |
| 50% | 0.521 | 0.611 | 0.588 | 0.623 | 3.3% |
| 75% | 0.362 | 0.450 | 0.429 | 0.461 | 1.9% |

The 2-site MPO is the Kronecker-product approximation of Van Loan and Pitsianis (1993).
MPO error on trained weights is only about 0.011 below the shuffled control, consistent with Q1.

### Q2. Which entropy predicts compressibility

![Rényi entropies](results_v2/figs/lean_q2_renyi.png)

Spearman rank correlation between entropy and truncation error at 50% stored size:

| Entropy | SVD error: all / within-role median | MPO error: all / within-role median |
|---|---|---|
| Rényi α = 1/4 | 0.964 / 0.978 | 0.217 / 0.970 |
| Rényi α = 1/2 | 0.971 / 0.988 | 0.243 / 0.975 |
| von Neumann (α = 1) | 0.974 / 0.979 | 0.298 / 0.980 |
| Rényi α = 2 | 0.950 / 0.900 | 0.428 / 0.969 |
| α = ∞ | 0.656 / 0.304 | 0.351 / 0.806 |

This matches the direction of Schuch et al. ([arXiv:0705.0292](https://arxiv.org/abs/0705.0292)): small-α Rényi
entropies control the truncation error, the largest Schmidt weight alone does not.
Caveat: for the SVD cut, the entropy and the error are functions of the same singular values, so a high correlation is partly built in.

### Q3. Entropy-guided budget vs. uniform budget

Same total stored size in every cell. Three compressors (truncated SVD, 4-site MPO, activation-aware SVD)
and four budget rules:

- **uniform**: every matrix keeps the same fraction;
- **by vN entropy**: matrix i keeps a fraction proportional to 2^(S_i − S_max);
- **by Rényi-½ entropy**: same with α = 1/2;
- **greedy on spectrum**: global greedy minimization of summed squared relative error, using the full spectrum.

WikiText-2 test perplexity (original model: 17.34), with 95% bootstrap intervals where shown:

| Compressor / budget rule | Linear weights 90% (whole model 92.1%) | Linear weights 74.7% (whole model 80.0%) |
|---|---|---|
| SVD / uniform | 5.3 × 10⁶ | 3.8 × 10⁷ |
| SVD / by vN entropy | 2,145 | 1.8 × 10⁷ |
| SVD / by Rényi-½ | 1.7 × 10⁵ | 1.5 × 10⁷ |
| SVD / greedy on spectrum | 331 | 57,060 |
| MPO / uniform | 7.9 × 10⁵ | 3.1 × 10⁷ |
| MPO / by vN entropy | 76,814 | 4.7 × 10⁹ |
| MPO / by Rényi-½ | 5.4 × 10⁵ | 4.0 × 10⁸ |
| MPO / greedy on spectrum | 628 | 1.1 × 10⁸ |
| Activation-aware SVD / uniform | 103.1 [84.3, 126.1] | 349.9 [293.7, 415.2] |
| **Activation-aware SVD / by vN entropy** | **29.8 [28.0, 31.6]** | **95.4 [85.8, 107.0]** |
| Activation-aware SVD / greedy on spectrum | 30.8 [29.0, 32.7] | 482.1 [361.1, 644.3] |

![Q3 allocation](results_v2/figs/lean_q3_allocation.png)

Paired bootstrap on the same windows (log perplexity ratio, 95% interval):

- Entropy budget vs. uniform, activation-aware SVD: −1.24 [−1.43, −1.06] at 90% and −1.30 [−1.45, −1.14] at 74.7%.
- Entropy budget vs. greedy-on-spectrum, activation-aware SVD: −0.034 [−0.042, −0.026] at 90%, −1.62 [−1.88, −1.38] at 74.7%.
  The greedy rule only looks at reconstruction error and removes a few matrices entirely.
- MPO is significantly worse than SVD under every non-uniform rule.

Weight-only SVD and MPO, without activation statistics, give unusable perplexities (10³ to 10⁹).
Only activation-aware SVD lands in a usable range.

### Disentangling before compressing

**Free transformations** (model function unchanged, nothing extra stored). MPO error at 50% stored size:

| Transformation | Before | After |
|---|---|---|
| Reorder MLP hidden neurons (spectral / PCA ordering) | 0.615 | 0.612 |
| Reorder residual-stream coordinates | 0.608 | 0.606 |
| Rotate the residual stream (SliceGPT-style invariance), PCA basis | 0.591 | 0.597 |
| Rotate the residual stream, random orthogonal | 0.591 | 0.603 |

The rotated model was checked to give the same perplexity as the original (16.12482 vs. 16.12482 on 16 windows).

**Paid disentangler.** Orthogonal gates U and V on either side of a 4-site MPO, trained by gradient descent to reduce
the truncation loss at the middle cut. Gate parameters are counted in the stored size.
Relative reconstruction error at 30% / 50% / 75% stored size, measured in the original basis:

| Matrix | SVD | MPO + gates | MPO, no gates |
|---|---|---|---|
| L10 k_proj | 0.703 / 0.546 / **0.371** | **0.669** / **0.500** / 0.378 | 0.758 / 0.617 / 0.457 |
| L10 q_proj | **0.633** / **0.485** / **0.340** | 0.683 / 0.532 / 0.394 | 0.764 / 0.630 / 0.457 |
| L10 o_proj | 0.696 / **0.536** / **0.376** | **0.682** / 0.543 / 0.403 | 0.745 / 0.618 / 0.445 |
| L10 down_proj | 0.733 / 0.592 / 0.430 | **0.666** / **0.534** / **0.401** | 0.755 / 0.616 / 0.462 |
| L20 v_proj | 0.742 / 0.595 / 0.421 | **0.675** / **0.507** / **0.385** | 0.764 / 0.623 / 0.462 |
| L20 up_proj | 0.725 / 0.578 / 0.414 | **0.668** / **0.536** / **0.402** | 0.756 / 0.616 / 0.462 |

Gates are counted as d(d−1)/2 rotation angles here. `results_v2/lean_summary.json` also has the more conservative
count with gates stored as dense d × d matrices; under that count the two MLP matrices still beat SVD at 30% and 50%.

On reconstruction error this is where a quantum-style structure beats the classical baseline at equal size.
The perplexity follow-up is Experiment B above: the advantage in error does not carry over to model quality.

## Limitations

- One model (SmolLM2-135M). Not replicated on GPT-2.
- Q3 perplexity uses the first 100 non-overlapping 1024-token windows of the WikiText-2 test set (102,300 scored tokens).
  The baseline on all 297 windows is 17.46 [16.88, 18.06]; on these 100 windows it is 17.34 [16.33, 18.39].
- Q3 covers two budgets only.
- The disentangler result is on 6 matrices, reconstruction error only, no perplexity.
- No fine-tuning after compression.
- Non-uniform rank reduction helping is consistent with existing classical work (e.g. LASER) and is not specific to quantum methods.
  MPO compression of neural networks and entanglement entropy on MPO bonds have also been studied before (see references).
  What is specific to this project is the per-matrix comparison against shuffled and random controls, and the
  equal-size comparison of entropy-guided vs. uniform budgets against an SVD baseline.

## Parameter accounting

| Item | Parameters |
|---|---|
| Whole model (tied embedding counted once) | 134,515,008 |
| 210 linear weights (q/k/v/o/gate/up/down × 30 layers) | 106,168,320 (78.9%) |
| Token embedding (shared with LM head) | 28,311,552 (21.0%) |
| Norms etc. | 35,136 |

"20% smaller" means 20% fewer stored parameters in the whole model. Only linear weights are compressed, so this
corresponds to keeping 74.67% of the linear weights. Rank-r SVD stores r(m+n) numbers; an MPO stores the entries of all its cores.

Sanity checks, all passed: MPO error decreases monotonically with bond dimension on all 210 matrices and reaches
6 × 10⁻¹⁵ at full bond; full-rank SVD error is 5 × 10⁻¹⁵; replacing every linear weight with its full-bond MPO
reconstruction reproduces the baseline perplexity; forward passes through MPO cores and through the dense
reconstruction agree to 9 × 10⁻¹⁴.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python code/get_data.py            # WikiText-2 (raw) into data/

cd code
python exp0_baseline.py            # parameter accounting, baseline perplexity, sanity checks
python lean_matrix_stats.py        # Q1 and MPO vs. SVD
python lean_q3.py                  # Q3 allocation experiment
python exp3_disentangle.py 1       # free transformations
python exp3_disentangle.py 2       # paid disentangler
python exp3b_disentangler_check.py
python exp6_paper_style.py         # Experiment A: free full-size gates, bond-1 middle
python exp5_sandwich_ppl.py        # Experiment B: counted gates vs. SVD, perplexity
python analyze_lean.py             # tables and figures
```

About one hour in total on an M4 MacBook with 16 GB. The versions in `requirements.txt` are the ones the results were
produced with (Python 3.14). Model weights are downloaded from Hugging Face on first use.

## Repository layout

```
code/
  common.py, complib.py        reshaping, entropies, MPO/SVD, parameter counting, perplexity, bootstrap
  exp0_baseline.py             accounting, baseline perplexity, sanity checks
  lean_matrix_stats.py         Q1, MPO vs. SVD
  lean_q3.py                   Q3
  exp3_disentangle.py          disentangling experiments
  exp3b_disentangler_check.py  reconstruction check for the paid disentangler
  exp6_paper_style.py          Experiment A (the paper's setting)
  exp5_sandwich_ppl.py         Experiment B (gates counted, perplexity)
  analyze_lean.py              tables and figures
  exp1_*, exp2_*, exp4_*       the original full-scale versions; not run to completion, kept for later
results_v2/
  lean_summary.json            every number quoted above
  figs/                        figures
docs/REPORT_zh.md              full write-up (in Chinese)
```

## References

- Aizpurua, Lorén, Jahromi, Singh, Orús. *Quantum Large Language Models via Tensor Network Disentanglers.* arXiv:2410.17397.
- Schuch, Wolf, Verstraete, Cirac. *Entropy scaling and simulability by matrix product states.* PRL 100, 030504 (2008). arXiv:0705.0292.
- Van Loan, Pitsianis. *Approximation with Kronecker products.* 1993.
- Novikov, Podoprikhin, Osokin, Vetrov. *Tensorizing Neural Networks.* arXiv:1509.06569.
- Gao et al. *Compressing deep neural networks by matrix product operators.* Phys. Rev. Research 2, 023300 (2020). arXiv:1904.06194.
- Liu et al. *Enabling Lightweight Fine-tuning for Pre-trained Language Model Compression based on Matrix Product Operators.* ACL 2021. arXiv:2106.02205.
- Ashkboos et al. *SliceGPT: Compress Large Language Models by Deleting Rows and Columns.* arXiv:2401.15024.
- Sharma, Ash, Misra. *The Truth is in There: Improving Reasoning in Language Models with Layer-Selective Rank Reduction (LASER).* arXiv:2312.13558.
- Lu. *Pre-registered tests of solid-state-physics-inspired LLM compression.* arXiv:2609.34292.
