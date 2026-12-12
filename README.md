# DEQUBIT

Sequence-to-sequence denoising of quantum measurement bitstrings for scalable error
mitigation.

![lint](../../actions/workflows/lint.yml/badge.svg)
![license](https://img.shields.io/badge/license-MIT-blue.svg)

Status: models, baselines, training and evaluation implemented; results on the
validation and test circuits of 3 to 13 qubits of dataset v5, and on Clifford circuits
of 11 to 112 qubits. The Streamlit demo is not implemented yet.

## Problem

Quantum computers return their results as measured bitstrings, and hardware noise
corrupts many of these measurements. Deep learning can turn a noisy output distribution
into the ideal one [1], but a distribution over n qubits has 2^n entries, so this does
not scale.

DEQUBIT corrects single bitstrings instead. The model reads one noisy measured
bitstring and chooses a small correction for it: keep it, or flip one or two bits. The
corrected shots of a circuit form the mitigated distribution. The number of possible
corrections grows with the square of the number of qubits instead of exponentially.

## Team

Mentor: Yuriy Pryyma.

| Name | GitHub | Role |
|---|---|---|
| Kateryna Suchok | [fro-og](https://github.com/fro-og) | Circuit and data generation, noise simulation, preprocessing, EDA |
| Roman Prokhorov | [MunenNoKage](https://github.com/MunenNoKage) | Models, action space, training, baselines, evaluation |

## Approach

```text
shots of a circuit -> shot counts -> model -> P(action | bitstring) for every measured bitstring
every shot moved by its action -> corrected distribution -> KL loss against P_target
```

- **Actions.** An action XORs a mask into the shot: keep it, flip one bit or flip two
  bits (radius 2: 16 actions for 5 qubits, 67 for 11).
- **Inputs.** A single shot cannot tell whether it is noise. The model therefore sees,
  for every bitstring, how often its neighbours x ^ m were measured compared with x
  itself (local counts), and three numbers on how spread the shots of the circuit are.
- **Circuit context.** The transpiled circuit is decoded into the errors that can hit
  every measured bit: the gate infidelity of its qubit (the sum of -log(1 - error)
  over every gate on it, so a qubit that few gates touched is unlikely to be wrong) and
  the calibrated readout errors of that qubit in both directions. All inputs grow with
  the number of qubits n, never with 2^n.
- **Models.** An MLP on the bits, the local counts, the context and the circuit
  context, trained for one number of qubits; and a shared scorer, one small network
  that scores every action from features that do not name a qubit (for example the
  gate infidelity of the flipped bits and the readout error the flip would undo), so
  one model is trained on circuits of every size and also corrects larger ones.
- **Training.** The action probabilities move the probability of every bitstring to
  its neighbours, which gives a predicted distribution. The loss compares it with the
  ideal distribution P_target of the circuit. Matching pairs of clean and noisy shots are
  not needed, because a single noisy shot has no single correct answer.

## Data

Dataset v5, simulated with Qiskit Aer by
[`data2/fixed_data_generation.py`](data2/fixed_data_generation.py); the description,
file layout and the changes from v4 are in [`data2/description.md`](data2/description.md),
the commands in the `data` target of the [`Makefile`](Makefile).

- Noise of a real IBM device: `AerSimulator.from_backend(FakeSherbrooke)` with the
  density matrix method, from a calibration snapshot with per-qubit T1 and T2, gate
  errors and asymmetric readout errors.
- Circuits on nested connected subsets of the device. Five families: QAOA, phase
  estimation (up to 6 qubits), hidden linear function, Bernstein-Vazirani and IQP. A
  circuit is a stack of 1 to 6 random circuits of one family, transpiled to the device.
- 45 * 2^n shots per circuit, about 45 for every possible bitstring: 360 at 3 qubits,
  92 160 at 11, 368 640 at 13. P_target from the exact statevector.
- Stored with every circuit: the gates of the transpiled circuit on every qubit and
  pair of qubits, the device qubit measured into every bit, and the calibration.

| Qubits | Training | Validation | Test |
|---|---|---|---|
| 3, 5, 6 | 2500 | 200 | 200 |
| 8, 9, 11 | 2000 | 160 | 160 |
| 12 | 160 | 80 | 80 |
| 13 | 60 | 40 | 40 |

The models are trained on 3 to 11 qubits. The 12 and 13 qubit circuits are only
evaluated; their training circuits are used to fit the baseline parameters. The files
take 1.7 GB and are not in git. Dataset v4 (92 160 shots for every size, QFT instead of
QAOA, random layers after every circuit) and its results are in
[`results/v4/`](results/v4/); the 5-qubit dataset of the midterm is in
[`data/`](data/README.md).

## Evaluation

| Method | Kind |
|---|---|
| No correction | The noisy distribution itself |
| Oracle | Shots drawn from P_target: the best any correction with this many shots can do |
| Thresholding | Removes very small probabilities [1] |
| Repolarizer | Inverts uniform depolarising noise, rate fitted on the training circuits [1] |
| Readout inversion | Inverts the calibrated readout errors of every measured qubit, in both directions [1] |
| MIX | Readout inversion, then the repolarizer [1]. The rate is fitted on the training circuits, computed from the gates of every circuit and their calibrated errors (physical rate), or that physical rate scaled by a factor fitted on the training circuits |
| Linear map | Least-squares 2^n x 2^n inverse of the noise, learned from the training circuits |
| HAMMER | Raises the probability of measured bitstrings whose Hamming neighbours were also measured often; no fitting, no calibration [4] |
| MLP, shared scorer | Learned, per-bitstring corrections |
| Per-qubit flip model | Learned, the same action probabilities for every shot; a control of the midterm (0.001), not in the current evaluation |

Metrics, computed against P_target:

- L1 distance and KL divergence;
- **L1 relative change** (main metric): change of the L1 distance as a fraction of the
  noisy L1 distance; negative means the correction helped. Reported as the median and
  the interquartile range over circuits;
- share of circuits the correction improved;
- mean number of flipped bits per shot.

Uncertainty: a 95% bootstrap interval of every median (circuits resampled; for the
learned models the median is averaged over the seeds), and a paired comparison of
every learned model with the best baseline of each size on the same circuits: the
median of the per-circuit differences with its bootstrap interval, the share of circuits
where the model is better, and the p-value of the Wilcoxon signed-rank test.

## Results

Validation circuits of dataset v5 (see Data). The learned models are the mean over 5
training seeds; every model and setting was chosen on dataset v4 before v5 was
generated. Both models are trained on 3 to 11 qubits: the MLP once per number of qubits,
the shared scorer once for all of them. At 12 and 13 qubits the shared scorer corrects
circuits larger than any it was trained on.

The corrections are expected ones: every bitstring moves its probability to its
neighbours with the action probabilities, which gives a distribution, like the output of
every baseline. With 360 shots at 3 qubits, drawing one action for every shot would add
sampling noise of its own (see the ablations).

Median L1 relative change (lower is better; 0 is no change, -1 a perfect correction):

| Method | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|
| Thresholding | -0.132 | -0.318 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Readout inversion | -0.061 | -0.067 | -0.055 | -0.100 | -0.083 | -0.087 | -0.063 | -0.071 |
| Repolarizer | -0.264 | -0.376 | -0.314 | -0.255 | -0.252 | -0.171 | -0.136 | -0.143 |
| MIX, fitted rate | -0.264 | -0.399 | -0.321 | -0.298 | -0.311 | -0.287 | -0.219 | -0.211 |
| MIX, physical rate | -0.238 | -0.403 | -0.370 | -0.290 | -0.319 | -0.278 | -0.234 | -0.200 |
| MIX, fitted physical rate | -0.264 | -0.432 | -0.368 | -0.314 | -0.329 | -0.281 | -0.237 | -0.193 |
| Linear map | -0.207 | -0.346 | -0.241 | -0.180 | -0.121 | | | |
| HAMMER | +1.080 | -0.046 | -0.258 | -0.204 | -0.237 | -0.206 | -0.284 | -0.214 |
| MLP | -0.350 | -0.478 | -0.533 | **-0.442** | **-0.461** | **-0.443** | | |
| Shared scorer | **-0.512** | **-0.569** | **-0.555** | -0.399 | -0.441 | -0.441 | **-0.416** | **-0.347** |
| Oracle | -0.486 | -0.738 | -0.809 | -0.789 | -0.814 | -0.845 | -0.886 | -0.881 |

Standard deviation of the median over seeds: at most 0.013, and 0.022 and 0.026 for the
shared scorer at 6 and 13 qubits. All numbers, per circuit family too:
[`results/metrics_validation.json`](results/metrics_validation.json), figures:
[`results/figures/`](results/figures/).

![Median L1 relative change by number of qubits](results/figures/l1_relative_change_by_qubits_validation.png)

- Both learned models beat every baseline at every size. The median paired difference
  of the shared scorer with the best baseline of each size is -0.14 to -0.23 at 3 to 9
  qubits and -0.42 at 11 (p < 1e-14), and the scorer is better on 74 to 91% of the
  circuits. At 12 qubits, which it never saw, it is ahead of HAMMER by -0.115 (p < 1e-5,
  74%); at 13 qubits by -0.087, but with 40 circuits this is not significant (95%
  interval [-0.137, 0.031], p = 0.10).
- The margin is much larger than on dataset v4 (+0.01 to -0.12 there): with about 45
  shots for every bitstring the noisy distribution is itself a rough estimate, and the
  baselines invert the noise on top of its sampling error, while the models were trained
  on circuits with the same number of shots.
- At 3 qubits the scorer is better than the oracle (-0.512 against -0.486). The oracle
  is 360 shots drawn from P_target and carries their sampling error; the expected
  correction is a smooth distribution and does not.
- One shared scorer for every size beats an MLP trained for each size at 3 to 6 qubits
  and is level with it at 11; at 8 and 9 qubits the MLP is ahead (-0.442 against
  -0.399, -0.461 against -0.441).
- The scorer improves 88% of the circuits at 3 qubits and 95 to 99% from 5 qubits on;
  MIX with the physical rate improves 85 to 96%.
- By family, the gain is largest on hidden linear function and Bernstein-Vazirani
  circuits up to 9 qubits (-0.86 to -0.90 against -0.78 to -0.82 on Bernstein-Vazirani
  at 6 to 9) and on IQP from 9 qubits on (-0.33 against -0.14 at 11). Bernstein-Vazirani has a
  single correct output, and from 11 qubits on HAMMER, which sharpens the distribution
  toward the most supported bitstring, is better there (-0.881 against -0.788 at 11,
  -0.887 against -0.713 at 13). On hidden linear function circuits MIX is better at 12
  and 13 qubits.

### Test circuits

The test circuits were evaluated once, after every choice above, with the same models
and settings ([`results/metrics_test.json`](results/metrics_test.json)):

| Method | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|
| Thresholding | -0.184 | -0.243 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Readout inversion | -0.079 | -0.064 | -0.050 | -0.086 | -0.083 | -0.091 | -0.054 | -0.066 |
| Repolarizer | -0.315 | -0.381 | -0.315 | -0.259 | -0.251 | -0.182 | -0.123 | -0.110 |
| MIX, fitted rate | -0.310 | -0.391 | -0.325 | -0.288 | -0.334 | -0.303 | -0.202 | -0.209 |
| MIX, physical rate | -0.279 | -0.427 | -0.349 | -0.285 | -0.322 | -0.279 | -0.196 | -0.210 |
| MIX, fitted physical rate | -0.321 | -0.467 | -0.344 | -0.309 | -0.333 | -0.299 | -0.198 | -0.198 |
| Linear map | -0.246 | -0.306 | -0.247 | -0.213 | -0.140 | | | |
| HAMMER | +1.079 | -0.114 | -0.187 | -0.263 | -0.209 | -0.236 | -0.228 | -0.225 |
| MLP | -0.363 | -0.502 | -0.449 | **-0.451** | **-0.429** | **-0.482** | | |
| Shared scorer | **-0.530** | **-0.552** | **-0.462** | -0.415 | -0.401 | -0.447 | **-0.394** | **-0.315** |
| Oracle | -0.429 | -0.746 | -0.788 | -0.803 | -0.819 | -0.844 | -0.879 | -0.859 |

![Median L1 relative change by number of qubits, test circuits](results/figures/l1_relative_change_by_qubits_test.png)

- The test confirms the validation results. The shared scorer beats the best baseline of
  every size from 3 to 12 qubits: median paired difference -0.13 to -0.30 at 3 to 9
  qubits, -0.39 at 11 and -0.12 at 12 (p < 1e-4), better on 72 to 93% of the circuits.
  At 13 qubits it is level with HAMMER (-0.012, 95% interval [-0.092, 0.069], p = 0.25).
- 95% interval of the scorer's median at 3 qubits: [-0.613, -0.458], against
  [-0.373, -0.269] for MIX with the fitted physical rate.
- The MLP is ahead of the shared scorer at 8 to 11 qubits (by 0.03 to 0.04) and behind
  it at 3 to 6, as on the validation circuits.
- The scorer improves 89 to 99% of the circuits at every size; the standard deviation of
  its median over seeds is at most 0.012, and 0.044 at 13 qubits.
- By family, the pattern is the same as on validation: HAMMER is better on
  Bernstein-Vazirani from 11 qubits on (-0.888 against -0.786 at 11), MIX and the
  repolarizer on hidden linear function circuits at 12 and 13 qubits, and on QAOA the
  scorer is behind MIX at 3 to 6 qubits (-0.20 against -0.23 at 3) and ahead at 8 to 12.

### Clifford circuits on 11 to 112 qubits

A density matrix of 14 qubits no longer fits in memory, so larger circuits come from
[`data2/clifford_generation.py`](data2/clifford_generation.py): Bernstein-Vazirani,
hidden shift and GHZ circuits on 11 to 112 qubits of the same device, under the device
noise twirled into Pauli noise (TV 0.01 from the full noise at 8 qubits), sampled with
Pauli frames; see [`data2/description.md`](data2/description.md), section 15. Their
ideal output has one or two bitstrings. 20 circuits per family and size, 92 160 shots.
112 is the largest subset of the device without broken qubits: the remaining 15 have
readout errors of 0.25 to 1 and couplings with error 1.

The shared scorer is the one above, trained on 3 to 11 qubits of dataset v5, without
retraining. [`dequbit.sparse`](src/dequbit/sparse.py) corrects only the measured
bitstrings, so nothing of size 2**n is built. Repolarizer and MIX subtract rate / 2**n
from every bitstring, which changes nothing at these sizes, and readout inversion
spreads every shot over 2**n bitstrings, so HAMMER, applied once or twice, is the
baseline. "Scorer, then HAMMER" applies HAMMER to the shots the scorer corrected, one
action drawn for every shot.

Median L1 relative change and mean probability of the ideal outputs (validation
circuits, 5 seeds; [`results/metrics_clifford_validation.json`](results/metrics_clifford_validation.json);
the oracle reaches -0.995 to -0.999). The last column is the median paired difference of
the scorer then HAMMER with the best baseline, HAMMER twice from 16 qubits on and HAMMER
once at 11 and 13.

| Qubits | P noisy | HAMMER | HAMMER twice | Shared scorer | Scorer, then HAMMER | P HAMMER twice | P scorer, then HAMMER | Paired difference |
|---|---|---|---|---|---|---|---|---|
| 11 | 0.750 | **-0.902** | -0.783 | -0.890 | -0.897 | 1.000 | 0.999 | -0.002 (p = 0.61) |
| 13 | 0.713 | -0.922 | -0.843 | -0.852 | **-0.924** | 1.000 | 0.998 | -0.006 (p = 0.005) |
| 16 | 0.628 | -0.942 | -0.983 | -0.845 | **-0.994** | 1.000 | 0.998 | -0.008 (p < 1e-5) |
| 20 | 0.505 | -0.935 | -0.987 | -0.821 | **-0.992** | 1.000 | 0.997 | -0.004 (p < 1e-3) |
| 24 | 0.446 | -0.937 | -0.982 | -0.783 | **-0.991** | 1.000 | 0.995 | -0.007 (p < 1e-3) |
| 32 | 0.327 | -0.930 | -0.987 | -0.753 | **-0.994** | 1.000 | 0.986 | +0.002 (p = 0.32) |
| 40 | 0.220 | -0.892 | -0.987 | -0.640 | **-0.992** | 1.000 | 0.982 | +0.006 (p = 0.09) |
| 48 | 0.179 | -0.890 | **-0.991** | -0.596 | **-0.991** | 0.999 | 0.970 | +0.008 (p < 1e-5) |
| 56 | 0.124 | -0.855 | **-0.989** | -0.456 | -0.985 | 0.999 | 0.965 | +0.014 (p < 1e-5) |
| 63 | 0.091 | -0.833 | -0.952 | -0.404 | **-0.976** | 0.998 | 0.962 | -0.006 (p = 0.89) |
| 80 | 0.041 | -0.704 | **-0.987** | -0.207 | -0.962 | 0.990 | 0.933 | +0.035 (p < 1e-7) |
| 100 | 0.017 | -0.385 | **-0.976** | -0.056 | -0.918 | 0.980 | 0.931 | +0.064 (p < 1e-7) |
| 112 | 0.009 | -0.287 | **-0.950** | -0.018 | -0.885 | 0.952 | 0.878 | +0.064 (p < 1e-8) |

![Probability of the ideal outputs of the Clifford circuits by number of qubits](results/figures/support_probability_clifford_validation.png)

- On circuits with one or two correct outputs HAMMER is the stronger tool. One pass of
  it beats the shared scorer alone at every size, and a second pass sharpens the
  distribution further: at 112 qubits, where 0.9% of the noisy shots are correct, HAMMER
  twice puts 95% of the probability on the ideal outputs.
- The scorer followed by HAMMER beats one pass of HAMMER from 13 qubits on, and stays
  within 0.015 of HAMMER twice up to 63 qubits: slightly ahead at 16 to 24 qubits,
  slightly behind at 48 and 56 (paired -0.008 to +0.014).
  From 80 qubits on HAMMER twice is better by 0.04 to 0.06: two sharpening passes reach
  farther than the scorer's two flips.
- Alone, the scorer improves every size but can only undo up to two flips, while at 63
  qubits most shots are farther from the correct answer. From 48 qubits on it moves
  almost all the probability that lies within two flips of the ideal outputs (0.413 at
  63 qubits), so a larger radius, not a better model, is what could still help there.
- Repeated sharpening only suits a single correct answer. At 11 and 13 qubits, where
  hidden shift and Bernstein-Vazirani circuits have two ideal outputs, HAMMER twice is
  worse than once (-0.783 against -0.902 at 11), and on the spread distributions of the
  main dataset one pass of HAMMER already does harm at 3 qubits (+1.08). The shared
  scorer is the only method here that helps on both kinds of circuits.
- Per family at 112 qubits (HAMMER twice / scorer then HAMMER): Bernstein-Vazirani
  -0.837 / -0.701, hidden shift -0.955 / -0.867, GHZ -0.979 / -0.974.
- The Clifford test circuits, evaluated once
  ([`results/metrics_clifford_test.json`](results/metrics_clifford_test.json)), give the
  same picture within 0.01 at every size. At 16 / 32 / 63 / 80 / 112 qubits HAMMER twice
  reaches -0.981 / -0.988 / -0.955 / -0.982 / -0.947, the scorer then HAMMER -0.989 /
  -0.993 / -0.978 / -0.962 / -0.889 and the scorer alone -0.844 / -0.744 / -0.406 /
  -0.206 / -0.018.

### Ablations

Every ablation is a variant of `ablation.variants` in the config, run with
`python -m dequbit ablate NAME`; metrics and figures are in
[`results/ablations/`](results/ablations/). Validation circuits, expected corrections;
variants that train their own models use seeds 0 to 2 (0 and 1 for the circuit
families), compared with the main models (5 seeds; the main scorer over the same seeds
differs by at most 0.012).

**Circuit context** (`no_circuit_context`):

| Variant | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|
| Shared scorer without circuit context | -0.441 | -0.530 | -0.414 | -0.368 | -0.414 | -0.396 | -0.406 | -0.355 |
| Shared scorer | -0.512 | -0.569 | -0.555 | -0.399 | -0.441 | -0.441 | -0.416 | -0.347 |
| MLP without circuit context | -0.311 | -0.449 | -0.381 | -0.430 | -0.452 | -0.422 | | |
| MLP | -0.350 | -0.478 | -0.533 | -0.442 | -0.461 | -0.443 | | |

The decoded circuit improves both models at every trained size: the shared scorer by
0.03 to 0.14 and the MLP by 0.01 to 0.15. It helps most on circuits with spread outputs
(phase estimation, IQP and QAOA: 0.17, 0.11 and 0.05 at 6 qubits) and not at all on
Bernstein-Vazirani, whose single correct output the counts alone already show. Unlike on
dataset v4, both models beat every baseline even without it (paired p < 1e-3 at 3 to 12
qubits): with few shots, what the models learn from the counts matters more than the
calibration.

**Sizes seen in training** (`trained_on_3_to_8_qubits`):

| Shared scorer trained on | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|
| 3 to 8 qubits | -0.523 | -0.575 | -0.560 | -0.419 | -0.349 | -0.304 | -0.293 | -0.236 |
| 3 to 11 qubits | -0.512 | -0.569 | -0.555 | -0.399 | -0.441 | -0.441 | -0.416 | -0.347 |
| Best baseline | -0.264 | -0.432 | -0.370 | -0.314 | -0.329 | -0.287 | -0.284 | -0.214 |

Trained on fewer sizes, the scorer is slightly better on those sizes and still beats
every baseline at 9 and 11 qubits (paired -0.19 and -0.36, p < 1e-10), but loses much of
its margin there, and at 12 and 13 qubits it is no better than HAMMER (paired +0.06). Training on the
largest affordable circuits is what carries it to unseen sizes.

**Neighbourhood counts** (`with_neighbourhood`): `use_neighbourhood` adds two inputs to
every pair of a bitstring and an action: how densely the bitstrings 1 and 2 flips away
from the destination were measured, relative to those of the bitstring itself. This is
the observation behind HAMMER, as an input the model can weigh.

| Shared scorer | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|
| Without neighbourhood counts | -0.512 | -0.569 | -0.555 | -0.399 | -0.441 | -0.441 | -0.416 | -0.347 |
| With neighbourhood counts | -0.516 | -0.560 | -0.571 | -0.409 | -0.460 | -0.478 | -0.482 | -0.430 |

The neighbourhood counts change nothing beyond the seed spread up to 8 qubits and add
0.02 to 0.08 from 9 on,
most at the unseen sizes 12 and 13, where the scorer then beats HAMMER by -0.18 and -0.14
(p < 0.01). They are not the main model because the sparse corrections of the Clifford
circuits below would need every neighbour of every destination.

**Unseen circuit families** (`without_qaoa`, `without_hlf`, `without_bv`,
`without_iqp`): the shared scorer trained without one family, evaluated on the circuits
of that family only, against the scorer trained on all families and the best baseline
on that family.

| Family | Shared scorer | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|
| QAOA | without QAOA | -0.026 | -0.130 | -0.211 | +0.049 | +0.035 | -0.005 | +0.022 | +0.112 |
| | all families | -0.067 | -0.220 | -0.306 | -0.277 | -0.307 | -0.371 | -0.355 | -0.273 |
| | best baseline | -0.123 | -0.294 | -0.313 | -0.232 | -0.209 | -0.220 | -0.200 | -0.191 |
| HLF | without HLF | -0.636 | -0.582 | -0.661 | -0.471 | -0.404 | -0.380 | -0.335 | -0.185 |
| | all families | -0.728 | -0.795 | -0.811 | -0.703 | -0.566 | -0.582 | -0.474 | -0.198 |
| | best baseline | -0.464 | -0.711 | -0.606 | -0.591 | -0.548 | -0.525 | -0.571 | -0.361 |
| BV | without BV | -0.609 | -0.841 | -0.843 | -0.869 | -0.816 | -0.750 | -0.680 | -0.652 |
| | all families | -0.761 | -0.886 | -0.903 | -0.904 | -0.864 | -0.788 | -0.740 | -0.713 |
| | best baseline | -0.313 | -0.815 | -0.797 | -0.784 | -0.815 | -0.881 | -0.901 | -0.887 |
| IQP | without IQP | -0.306 | -0.239 | -0.237 | -0.212 | -0.197 | -0.217 | -0.254 | -0.263 |
| | all families | -0.469 | -0.302 | -0.316 | -0.297 | -0.311 | -0.325 | -0.310 | -0.341 |
| | best baseline | -0.263 | -0.299 | -0.290 | -0.241 | -0.147 | -0.137 | -0.116 | -0.165 |

A family missing from training costs the scorer 0.04 to 0.39 on that family. Without
QAOA it does not correct QAOA circuits at all, and from 8 qubits on it does slight harm.
Unseen Bernstein-Vazirani circuits are still corrected better than by the best baseline
up to 8 qubits, unseen IQP circuits at 3 qubits and from 9 qubits on. What the scorer learns is partly specific to the
families it was trained on, so the training set should cover the families it will
correct.

**Sampled and most probable corrections** (`sampled_inference`): one action drawn for
every shot, as a correction of the shots themselves, instead of the expected
distribution. The main models are not retrained.

| Shared scorer | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|
| Expected | -0.512 | -0.569 | -0.555 | -0.399 | -0.441 | -0.441 | -0.416 | -0.347 |
| Sampled | -0.293 | -0.527 | -0.415 | -0.337 | -0.415 | -0.415 | -0.390 | -0.329 |
| Most probable action | -0.109 | -0.270 | -0.142 | +0.047 | -0.175 | -0.204 | -0.146 | -0.008 |
| Best baseline | -0.264 | -0.432 | -0.370 | -0.314 | -0.329 | -0.287 | -0.284 | -0.214 |

Drawing an action for every shot adds the sampling error of one more draw, which costs
0.22 at 3 qubits, where there are only 360 shots, 0.04 to 0.14 at 5 to 8 qubits and 0.02
to 0.03 from 9 qubits on. Sampled corrections still beat every baseline from 5 to 12
qubits (paired p < 1e-4) and are level with MIX at 3 qubits and with HAMMER at 13
(p = 0.15 and 0.13). The most probable action for every shot is
much worse: it moves every shot of a bitstring the same way.

**Calibration drift** (`calibration_noise_20`, `calibration_noise_50`): every error rate
of the evaluated circuits is multiplied by a random factor exp(sigma * N(0, 1)) before
the models and the physical baselines read it, as if the calibration were taken hours
before the circuits ran. The models are not retrained.

| Method | sigma | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|
| Shared scorer | 0 | -0.512 | -0.569 | -0.555 | -0.399 | -0.441 | -0.441 | -0.416 | -0.347 |
| | 0.2 | -0.506 | -0.578 | -0.554 | -0.406 | -0.436 | -0.442 | -0.423 | -0.311 |
| | 0.5 | -0.474 | -0.561 | -0.545 | -0.408 | -0.427 | -0.416 | -0.430 | -0.284 |
| MIX, fitted physical rate | 0 | -0.264 | -0.432 | -0.368 | -0.314 | -0.329 | -0.281 | -0.237 | -0.193 |
| | 0.2 | -0.257 | -0.427 | -0.375 | -0.316 | -0.327 | -0.284 | -0.233 | -0.177 |
| | 0.5 | -0.238 | -0.416 | -0.372 | -0.313 | -0.331 | -0.284 | -0.231 | -0.146 |

A drift of about 20% changes the scorer by less than 0.01 up to 12 qubits; a drift of
50% costs it at most 0.04 there and 0.06 at 13 qubits, and it stays ahead of every
baseline from 3 to 12 qubits. At 13 qubits it is then level with HAMMER, which reads no
calibration.

A learning rate of 3e-3, cosine decay, batches of 256 circuits, radius 3, the relative
loss, a wider network and a wider MLP changed the mean over sizes by less than the seed
spread (0.008) or made it worse in the hyperparameter search on dataset v4; training for
30 000 instead of 10 000 steps was the only clear gain. Applying the trained scorer
twice over-corrects (-0.44 becomes -0.01 at 11 qubits on v4).

The results on dataset v4, with the robustness to the number of shots, are in
[`results/v4/`](results/v4/); the 5-qubit results of the midterm, with the ablations of
the local counts and the radius, in [`results/experiments.md`](results/experiments.md).

## Plan

1. **Done.** Fixed-depth Pauli gadget circuits on 5 qubits: baselines, the learned
   models, ablations and error analysis on the validation circuits.
2. **Done.** Circuits of five families transpiled to a simulated IBM device, with the
   decoded circuit and the calibration as model inputs.
3. **Done.** 3 to 11 qubits for training, 12 and 13 for the transfer of the shared
   scorer. 14 qubits need a 4.3 GB density matrix per simulation and were left out.
4. **Done.** HAMMER as a baseline, confidence intervals and paired tests, ablations of
   the inputs, the training sizes and the circuit families, robustness to calibration
   drift and to the number of shots.
5. **Done.** Clifford circuits on up to 112 qubits with Pauli-twirled device noise, and
   corrections of the measured bitstrings only, for circuits too large for 2**n
   vectors.
6. **Done.** Dataset v5 (45 * 2^n shots, stacked circuits of one family, QAOA): every
   model, baseline and ablation rerun with the settings chosen on v4, and the test
   circuits evaluated once.

## Quick start

```bash
git clone https://github.com/MunenNoKage/DEQUBIT.git && cd DEQUBIT
python -m venv .venv
.venv/Scripts/activate              # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
pre-commit install
```

`make setup` does the same in one step, if you have `make`.

## Usage

```bash
python -m dequbit train --all       # every model of evaluation.models, every seed
python -m dequbit train --model shared_scorer --seed 1
python -m dequbit evaluate          # models and baselines on the validation circuits
python -m dequbit ablate no_circuit_context   # one variant of ablation.variants
python -m dequbit evaluate-clifford # shared scorer and HAMMER on Clifford circuits up to 112 qubits
python -m dequbit evaluate --split test
python -m dequbit --set actions.radius=1 train --model mlp   # change one config value
make data                           # regenerate data_v5/: several hours, see data2/description.md
streamlit run app/streamlit_app.py  # interactive demo
```

All paths, hyperparameters and the seed are in [`config/default.yaml`](config/default.yaml).
`make reproduce` trains every model with every seed and evaluates them: about three
hours on a laptop GPU (RTX 4060), much longer on a CPU. `training.device: auto` uses a
GPU when PyTorch finds one; `requirements.txt` installs the CPU build.

In a notebook or a script the same steps are plain functions:

```python
from dequbit.config import load_config
from dequbit.pipeline import evaluate_split, load_split, train_model

config = load_config()
validation = load_split(config, "validation", num_qubits=5)  # counts, targets, metadata
model, history = train_model(config, "shared_scorer", seed=0, num_qubits=None)  # all sizes
metrics, changes = evaluate_split(config, "validation")
```

## Repository structure

```text
src/dequbit/
    config.py           loads config/default.yaml
    dataset.py          reads the .h5 files into shot counts, circuit metadata, qubit features
    features.py         model inputs: local counts, context, circuit context
    actions.py          action space, distributions built from corrected shots
    models/             mlp, shared_scorer, per_qubit; build, save, load
    baselines.py        oracle, thresholding, repolarizer, readout inversion, MIX, linear map, HAMMER
    training.py         loss, training loop, early stopping
    metrics.py          L1, KL, L1 relative change, improved share, flipped bits,
                        bootstrap intervals, paired comparison, Wilcoxon test
    evaluate.py         corrected circuits, metrics of every method, figures
    utils.py            seeding, logging, environment
    sparse.py           corrections and metrics on the measured bitstrings only
    pipeline.py         load circuits, train a model, evaluate every method
    cli.py              python -m dequbit train | evaluate | evaluate-clifford | ablate
data2/                  fixed_data_generation.py of the current dataset (v5), generation.py
                        of v4, clifford_generation.py of the large Clifford circuits,
                        description.md
data_v5/, data_clifford/  generated .h5 files, not committed
data/                   the 5-qubit dataset of the midterm, data card
config/default.yaml     paths, hyperparameters, seed
tests/                  one test file per module
notebooks/              01-04, see notebooks/README.md
app/                    Streamlit demo
models/                 trained weights, not committed
results/                metrics_*.json, figures/, ablations/, experiments.md; v4/, midterm/
docs/                   CONTRIBUTING.md, proposal/, poster/, slides/
```

## Reproducibility

- Seed 42 for the oracle and the sampled corrections; the learned models use the
  training seeds 0 to 4 (`evaluation.seeds`). The splits are separate files with their
  own generation seeds.
- `make reproduce` (or `python -m dequbit train --all` and `python -m dequbit evaluate`)
  rebuilds [`results/metrics_validation.json`](results/metrics_validation.json); running
  the evaluation twice gives identical numbers.
- The models above were trained and evaluated with Python 3.13.7, NumPy 2.5.3 and
  PyTorch 2.14.0 (CUDA 13.0) on an RTX 4060 laptop GPU under Windows 11; the
  environment of the evaluation is also stored in every metrics file. Training on a CPU
  gives results that differ in the last digits.

## Development

```bash
flake8 src/ tests/ app/ && black --check src/ tests/ app/ && isort --check src/ tests/ app/
black src/ tests/ app/ && isort src/ tests/ app/       # auto-fix
pytest
```

Pre-commit hooks run the same checks before each commit, see
`.pre-commit-config.yaml`. Commit conventions are in
[`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md).

## AI usage

| Tool | Used for | How the result was checked |
|---|---|---|
| Claude Code | Writing code, tests, experiments and documentation; explaining methods | Every change reviewed step by step, unit tests, rerunning the evaluation, comparing results with the paper and with ablations |

## Contribution statement

| Member | Responsible for |
|---|---|
| Kateryna Suchok | Circuit generation, data generation, noise simulation, preprocessing, EDA and analysis notebooks, documentation |
| Roman Prokhorov | Model architecture design, action-space formulation, training pipeline, loss functions and regularisation, hyperparameter tuning, baselines, evaluation and metrics, documentation |

Both members agree with this division of work.

## References

1. L. Placidi et al. Deep learning approaches to quantum error mitigation.
   arXiv:2601.14226, 2026. <https://arxiv.org/abs/2601.14226>
2. H. Patil, D. Baron, H. Zhou. Q-Cluster: quantum error mitigation through
   noise-aware unsupervised learning. arXiv:2504.10801, 2025.
   <https://arxiv.org/abs/2504.10801>
3. H. Liao et al. Machine learning for practical quantum error mitigation. Nature
   Machine Intelligence, 2024. <https://arxiv.org/abs/2309.17368>
4. S. Tannu, P. Das, R. Ayanzadeh, M. Qureshi. HAMMER: boosting fidelity of noisy
   quantum circuits by exploiting Hamming behavior of erroneous outcomes. ASPLOS 2022.
   <https://arxiv.org/abs/2208.09371>

## License and citation

| | License | Notes |
|---|---|---|
| Code | MIT, see [`LICENSE`](LICENSE) | |
| Data | See [`data/README.md`](data/README.md) | Not covered by the code license |
| Trained weights | The data's terms and the code license | See [`models/README.md`](models/README.md) |
| Text, poster, slides | CC BY 4.0 | |

Citation metadata: [`CITATION.cff`](CITATION.cff).
