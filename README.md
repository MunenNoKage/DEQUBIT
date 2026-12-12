# DEQUBIT

Correcting noisy quantum measurements one bitstring at a time.

![lint](../../actions/workflows/lint.yml/badge.svg)
![license](https://img.shields.io/badge/license-MIT-blue.svg)

## What this project does

A quantum circuit is run many times. Every run, called a shot, ends by measuring all
qubits, which gives a bitstring such as `01101`. Counting how often each bitstring
appears gives the output distribution of the circuit. On a real device, noise flips some
of the measured bits, so the measured distribution differs from the ideal one. Error
mitigation tries to recover the ideal distribution from the noisy shots.

Neural networks can learn to map a whole noisy distribution to the ideal one [[1]](#references). For n
qubits such a distribution has 2^n numbers, about a million at 20 qubits, so this does not
work for large circuits. Other methods predict a few expectation values [[3]](#references), or use the
fact that wrong bitstrings are usually close to correct ones [[2]](#references), [[4]](#references).

DEQUBIT corrects one measured bitstring at a time. For every bitstring, the model gives
the probability that it is correct and the probabilities that one or two of its bits were
flipped by noise. Moving the shots according to these probabilities gives the corrected
distribution. The model only looks at the measured bitstrings and their close neighbours,
so nothing of size 2^n is needed.

## Main result

Test circuits, which were not used for any decision. The number is the median L1
relative change over the circuits: -1 is a perfect correction, 0 is no change, and lower
is better (details in [How results are measured](#how-results-are-measured)).

| Qubits | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|
| Best classical method | -0.321 | -0.467 | -0.349 | -0.309 | -0.334 | -0.303 | -0.228 | -0.225 |
| MLP, one model per size | -0.363 | -0.502 | -0.449 | **-0.451** | **-0.429** | **-0.482** | | |
| Shared scorer, one model for all sizes | **-0.530** | **-0.552** | **-0.462** | -0.415 | -0.401 | -0.447 | **-0.394** | **-0.315** |

The shared scorer is one small network with about 5 000 parameters, trained on circuits
of 3 to 11 qubits. It is better than the best classical method at every size from 3 to 12
qubits (p < 1e-4) and level with it at 13 qubits. Circuits of 12 and 13 qubits were never
used in its training. Results on circuits of up to 112 qubits are in
[Large circuits](#large-circuits-11-to-112-qubits).

## Team

Mentor: Yuriy Pryyma.

| Name | GitHub | Role |
|---|---|---|
| Kateryna Suchok | [fro-og](https://github.com/fro-og) | Circuit and data generation, noise simulation, preprocessing, EDA |
| Roman Prokhorov | [MunenNoKage](https://github.com/MunenNoKage) | Models, action space, training, baselines, evaluation |

## How it works

```text
noisy shots of a circuit -> count every bitstring -> model -> probability of every action
                                                              for every measured bitstring
shots moved by these probabilities -> corrected distribution -> compared with the ideal one
```

1. The shots of one circuit are counted: how many times every bitstring was measured.
2. For every measured bitstring the model considers a fixed set of actions: keep it,
   flip one bit, or flip two bits. That is 16 actions for 5 qubits and 67 for 11.
3. A single shot cannot show that it is wrong, but its neighbours can. If `01101` was
   measured 3 times and `01100`, one flip away, 300 times, then `01101` is probably a
   noisy `01100`. So for every action the model gets the count of the bitstring it leads
   to, compared with the count of the original bitstring. It also gets three numbers that
   describe how spread out the shots of the circuit are.
4. The model also knows the device. From the transpiled circuit and the device
   calibration it gets, for every measured bit, how much gate noise its qubit received
   and how often that qubit is read wrong, separately for a 0 read as 1 and a 1 read as 0.
   All inputs grow with the number of qubits n, never with 2^n.
5. The output is a probability for every action of every measured bitstring. Every
   bitstring passes its probability on to its neighbours in these proportions, which
   gives the corrected distribution.
6. In training, the corrected distribution is compared with the ideal distribution of
   the circuit, known from the simulation, using the KL divergence, a standard distance
   between distributions. No pairs of clean and noisy shots are needed.

There are two models:

- The MLP is a standard fully connected network. It sees the bits of the bitstring, so it
  can learn something about individual qubits, but its input size depends on n, so one
  MLP is trained for every number of qubits.
- The shared scorer is one small network that gives a score to every pair of a bitstring
  and an action. Its features never refer to a particular qubit: for example, the gate
  noise of the flipped bits and the readout error the flip would undo. So one model is
  trained on circuits of all sizes at once and can also correct sizes it has never seen.

## Data

Dataset v5 is simulated with Qiskit Aer by
[`data2/fixed_data_generation.py`](data2/fixed_data_generation.py). The file layout and
the changes from earlier versions are in [`data2/description.md`](data2/description.md),
the commands in the `data` target of the [`Makefile`](Makefile).

- Noise of a real IBM device, FakeSherbrooke, simulated with density matrices. Every qubit
  has its own relaxation times, gate errors and readout errors, and the readout errors
  differ for 0 and 1.
- Circuits of five families: QAOA, phase estimation (up to 6 qubits), hidden linear
  function (HLF), Bernstein-Vazirani (BV) and IQP. One circuit is a stack of 1 to 6
  random circuits of the same family, transpiled to connected qubits of the device.
- 45 shots per possible bitstring: 360 shots at 3 qubits, 92 160 at 11, 368 640 at 13.
  The ideal distribution comes from the exact statevector.
- Every circuit also stores the gates applied to every qubit and pair of qubits, the
  device qubit behind every measured bit, and the device calibration.

| Qubits | Training | Validation | Test |
|---|---|---|---|
| 3, 5, 6 | 2500 | 200 | 200 |
| 8, 9, 11 | 2000 | 160 | 160 |
| 12 | 160 | 80 | 80 |
| 13 | 60 | 40 | 40 |

The models are trained on 3 to 11 qubits. Circuits of 12 and 13 qubits are only
evaluated; their training circuits are used to fit the classical methods. The files take
1.7 GB and are not in git.

The model settings were chosen on an earlier dataset, v4, with 92 160 shots at every size
and QFT instead of QAOA. Its results are in [`results/v4/`](results/v4/).

## How results are measured

Every correction is compared with the ideal distribution of the circuit.

- The L1 distance between two distributions is the sum of the absolute differences of
  their probabilities: 0 for identical distributions, 2 for distributions with nothing in
  common.
- The L1 relative change is (L1 after correction - L1 before) / L1 before. A value of
  -0.4 means the correction removed 40% of the error; a positive value means it made the
  distribution worse. Tables report the median over the circuits.
- Also reported: the KL divergence, the share of circuits the correction improved, and
  the mean number of flipped bits per shot.

To check that a difference is not luck, a model and the best classical method are
compared on the same circuits. We report the median of the per-circuit differences with a
95% bootstrap interval, the share of circuits where the model is better, and the p-value
of the Wilcoxon signed-rank test. A small p-value means the difference is unlikely to be
chance. Learned models are trained with 5 seeds, and their results are averaged over the
seeds.

Classical methods used for comparison:

| Method | What it does |
|---|---|
| No correction | The noisy distribution itself |
| Oracle | Shots drawn from the ideal distribution: what a noiseless device with the same number of shots would give |
| Thresholding | Sets very small probabilities to zero [[1]](#references) |
| Readout inversion | Undoes the known readout errors of every qubit [[1]](#references) |
| Repolarizer | Treats part of the noise as a uniform background and removes it; the size of that part is fitted on training circuits [[1]](#references) |
| MIX | Readout inversion, then the repolarizer [[1]](#references). Three versions: the rate is fitted on training circuits, computed from the gates of each circuit and their known errors (physical rate), or the physical rate scaled by one fitted factor |
| Linear map | A 2^n x 2^n matrix from noisy to ideal distributions, fitted on training circuits; it needs at least 2^n training circuits, so it stops at 9 qubits |
| HAMMER | Moves probability to bitstrings with many frequently measured neighbours [[4]](#references) |

## Results

### Validation circuits

Median L1 relative change. Lower is better, and the best method of every size is in bold.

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

The median varies over seeds by at most 0.013 (0.022 and 0.026 for the shared scorer at 6
and 13 qubits). All numbers, also per circuit family, are in
[`results/metrics_validation.json`](results/metrics_validation.json), and the figures in
[`results/figures/`](results/figures/).

![Median L1 relative change by number of qubits](results/figures/l1_relative_change_by_qubits_validation.png)

- Both learned models are better than every classical method at every size they were
  trained for. Compared with the best classical method on the same circuits, the shared
  scorer gains 0.14 to 0.23 at 3 to 9 qubits and 0.42 at 11 (p < 1e-14), and it is better
  on 74% to 91% of the circuits.
- At 12 qubits, a size it never saw, the shared scorer is ahead of HAMMER by 0.115
  (p < 1e-5). At 13 qubits it is ahead by 0.087, but with 40 circuits this is not
  significant (p = 0.10).
- At 3 qubits the shared scorer is even better than the oracle (-0.512 against -0.486).
  The oracle consists of only 360 shots and keeps their random sampling error, while the
  corrected distribution partly smooths it out.
- The shared scorer, one model for all sizes, beats the MLPs at 3 to 6 qubits and is level
  at 11. At 8 and 9 qubits the MLP is ahead (-0.442 against -0.399, -0.461 against
  -0.441).
- The shared scorer improves 88% of the circuits at 3 qubits and 95% to 99% from 5 qubits
  on. MIX with the physical rate improves 85% to 96%.
- Bernstein-Vazirani and HLF circuits, which have few correct outputs, gain the most up
  to 8 qubits. From 11 qubits on, HAMMER is better on Bernstein-Vazirani (-0.881 against
  -0.788 at 11), and MIX is better on HLF at 12 and 13 qubits. On IQP the shared scorer
  is far ahead from 9 qubits on (-0.33 against -0.14 at 11).

### Test circuits

The test circuits were evaluated once, after all choices were made, with the same models
and settings ([`results/metrics_test.json`](results/metrics_test.json)).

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

- The test confirms the validation results. Compared with the best classical method on
  the same circuits, the shared scorer gains 0.13 to 0.30 at 3 to 9 qubits, 0.39 at 11 and
  0.12 at 12 (p < 1e-4), and it is better on 72% to 92% of the circuits. At 13 qubits it
  is level with HAMMER (difference 0.012, p = 0.25).
- As on validation, the MLP is ahead of the shared scorer at 8 to 11 qubits (by 0.03 to
  0.04) and behind it at 3 to 6.
- The shared scorer improves 89% to 99% of the circuits at every size.

### Large circuits: 11 to 112 qubits

A density matrix of 14 qubits no longer fits in memory. Larger circuits are therefore
Clifford circuits, which can be simulated at any size:
Bernstein-Vazirani, hidden shift and GHZ circuits on 11 to 112 qubits of the same device,
generated by [`data2/clifford_generation.py`](data2/clifford_generation.py). The device
noise is approximated by Pauli noise, which at 8 qubits differs from the full noise by a
total variation distance of 0.01 (details in
[`data2/description.md`](data2/description.md), section 15). These circuits have one or
two correct outputs. There are 20 circuits per family and size, with 92 160 shots each.
112 qubits is the largest part of the device without broken qubits.

The shared scorer is the same model as above, without retraining. It corrects only the
measured bitstrings ([`dequbit.sparse`](src/dequbit/sparse.py)). The repolarizer and MIX
change almost nothing at these sizes, and readout inversion would need 2^n numbers, so
HAMMER, applied once or twice, is the classical method here. "Scorer, then HAMMER" applies
HAMMER to the shots corrected by the shared scorer.

Validation circuits, median L1 relative change
([`results/metrics_clifford_validation.json`](results/metrics_clifford_validation.json)).
"Correct before" is the share of noisy shots that are correct. The last column compares
"scorer, then HAMMER" with the best HAMMER variant on the same circuits; negative means
the combination is better.

| Qubits | Correct before | HAMMER | HAMMER twice | Shared scorer | Scorer, then HAMMER | Difference |
|---|---|---|---|---|---|---|
| 11 | 0.750 | **-0.902** | -0.783 | -0.890 | -0.897 | -0.002 (p = 0.61) |
| 13 | 0.713 | -0.922 | -0.843 | -0.852 | **-0.924** | -0.006 (p = 0.005) |
| 16 | 0.628 | -0.942 | -0.983 | -0.845 | **-0.994** | -0.008 (p < 1e-5) |
| 20 | 0.505 | -0.935 | -0.987 | -0.821 | **-0.992** | -0.004 (p < 1e-3) |
| 24 | 0.446 | -0.937 | -0.982 | -0.783 | **-0.991** | -0.007 (p < 1e-3) |
| 32 | 0.327 | -0.930 | -0.987 | -0.753 | **-0.994** | +0.002 (p = 0.32) |
| 40 | 0.220 | -0.892 | -0.987 | -0.640 | **-0.992** | +0.006 (p = 0.09) |
| 48 | 0.179 | -0.890 | **-0.991** | -0.596 | **-0.991** | +0.008 (p < 1e-5) |
| 56 | 0.124 | -0.855 | **-0.989** | -0.456 | -0.985 | +0.014 (p < 1e-5) |
| 63 | 0.091 | -0.833 | -0.952 | -0.404 | **-0.976** | -0.006 (p = 0.89) |
| 80 | 0.041 | -0.704 | **-0.987** | -0.207 | -0.962 | +0.035 (p < 1e-7) |
| 100 | 0.017 | -0.385 | **-0.976** | -0.056 | -0.918 | +0.064 (p < 1e-7) |
| 112 | 0.009 | -0.287 | **-0.950** | -0.018 | -0.885 | +0.064 (p < 1e-8) |

![Probability of the ideal outputs of the Clifford circuits by number of qubits](results/figures/support_probability_clifford_validation.png)

- HAMMER is built for circuits with one or two correct outputs and is the stronger method
  here. Applied twice, it puts 95% of the probability on the correct outputs at 112
  qubits, where less than 1% of the noisy shots are correct.
- The shared scorer alone improves every size, but less and less: it can undo at most two
  flips per shot, and at 63 qubits most wrong shots are further away.
- Scorer, then HAMMER stays within 0.015 of HAMMER twice up to 63 qubits. From 80 qubits
  on, HAMMER twice is better by 0.04 to 0.06.
- Applying HAMMER twice only suits a single correct answer. It is worse than one pass at
  11 and 13 qubits, where some circuits have two correct outputs, and on the spread
  outputs of dataset v5 even one pass of HAMMER makes 3-qubit circuits much worse (+1.08).
  The shared scorer helps on both kinds of circuits.
- The Clifford test circuits
  ([`results/metrics_clifford_test.json`](results/metrics_clifford_test.json)) give the
  same results within 0.01 at every size.

### Ablations

Each ablation changes one thing and repeats the evaluation on the validation circuits. It
is defined in `ablation.variants` in the config and run with
`python -m dequbit ablate NAME`. Results are in [`results/ablations/`](results/ablations/).
Variants that train new models use seeds 0 to 2 (0 and 1 for the circuit families).

#### Device information (`no_circuit_context`)

| Model | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|
| Shared scorer without device information | -0.441 | -0.530 | -0.414 | -0.368 | -0.414 | -0.396 | -0.406 | -0.355 |
| Shared scorer | -0.512 | -0.569 | -0.555 | -0.399 | -0.441 | -0.441 | -0.416 | -0.347 |
| MLP without device information | -0.311 | -0.449 | -0.381 | -0.430 | -0.452 | -0.422 | | |
| MLP | -0.350 | -0.478 | -0.533 | -0.442 | -0.461 | -0.443 | | |

The gate and readout errors of every bit improve the shared scorer by 0.03 to 0.14 and
the MLP by 0.01 to 0.15 at the trained sizes. They help most on circuits with spread
outputs (phase estimation, IQP and QAOA) and do not help on Bernstein-Vazirani. Even
without them, both models beat every classical method (p < 1e-3 at 3 to 12 qubits).

#### Sizes used in training (`trained_on_3_to_8_qubits`)

| Shared scorer trained on | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|
| 3 to 8 qubits | -0.523 | -0.575 | -0.560 | -0.419 | -0.349 | -0.304 | -0.293 | -0.236 |
| 3 to 11 qubits | -0.512 | -0.569 | -0.555 | -0.399 | -0.441 | -0.441 | -0.416 | -0.347 |
| Best classical method | -0.264 | -0.432 | -0.370 | -0.314 | -0.329 | -0.287 | -0.284 | -0.214 |

Trained on 3 to 8 qubits only, the shared scorer is slightly better on those sizes. It
still beats every classical method at 9 and 11 qubits (p < 1e-10), but with a much smaller
margin, and at 12 and 13 qubits it is no better than HAMMER. To correct large circuits
well, it has to be trained on the largest circuits available.

#### Neighbourhood counts (`with_neighbourhood`)

This variant adds two inputs for every pair of a bitstring and an action: how often the
bitstrings one and two flips away from the destination were measured, compared with the
neighbours of the original bitstring. HAMMER is based on the same idea.

| Shared scorer | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|
| Without neighbourhood counts | -0.512 | -0.569 | -0.555 | -0.399 | -0.441 | -0.441 | -0.416 | -0.347 |
| With neighbourhood counts | -0.516 | -0.560 | -0.571 | -0.409 | -0.460 | -0.478 | -0.482 | -0.430 |

Up to 8 qubits the difference is within the seed variation. From 9 qubits on it adds 0.02
to 0.08, most at 12 and 13 qubits, where the scorer then beats HAMMER by 0.18 and 0.14
(p < 0.01). It is not part of the main model because the corrections of the large
Clifford circuits cannot compute these counts.

#### Circuit families not seen in training (`without_qaoa`, `without_hlf`, `without_bv`, `without_iqp`)

The shared scorer is trained without one family and evaluated on that family only.

| Family | Shared scorer | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|
| QAOA | without QAOA | -0.026 | -0.130 | -0.211 | +0.049 | +0.035 | -0.005 | +0.022 | +0.112 |
| | all families | -0.067 | -0.220 | -0.306 | -0.277 | -0.307 | -0.371 | -0.355 | -0.273 |
| | best classical method | -0.123 | -0.294 | -0.313 | -0.232 | -0.209 | -0.220 | -0.200 | -0.191 |
| HLF | without HLF | -0.636 | -0.582 | -0.661 | -0.471 | -0.404 | -0.380 | -0.335 | -0.185 |
| | all families | -0.728 | -0.795 | -0.811 | -0.703 | -0.566 | -0.582 | -0.474 | -0.198 |
| | best classical method | -0.464 | -0.711 | -0.606 | -0.591 | -0.548 | -0.525 | -0.571 | -0.361 |
| BV | without BV | -0.609 | -0.841 | -0.843 | -0.869 | -0.816 | -0.750 | -0.680 | -0.652 |
| | all families | -0.761 | -0.886 | -0.903 | -0.904 | -0.864 | -0.788 | -0.740 | -0.713 |
| | best classical method | -0.313 | -0.815 | -0.797 | -0.784 | -0.815 | -0.881 | -0.901 | -0.887 |
| IQP | without IQP | -0.306 | -0.239 | -0.237 | -0.212 | -0.197 | -0.217 | -0.254 | -0.263 |
| | all families | -0.469 | -0.302 | -0.316 | -0.297 | -0.311 | -0.325 | -0.310 | -0.341 |
| | best classical method | -0.263 | -0.299 | -0.290 | -0.241 | -0.147 | -0.137 | -0.116 | -0.165 |

A family left out of training costs the shared scorer 0.04 to 0.39 on that family. QAOA
circuits are not corrected at all when QAOA was left out, and from 8 qubits on they get
slightly worse. Unseen Bernstein-Vazirani circuits are still corrected better than by any
classical method up to 8 qubits. The training data should include the circuit families
the model will be used on.

#### Sampled and most probable actions (`sampled_inference`)

The main results use the expected correction: every bitstring passes its probability to
its neighbours in proportion to the action probabilities. Here one action is drawn for
every shot instead, or every shot gets the most probable action of its bitstring. The
models are not retrained.

| Shared scorer | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|
| Expected | -0.512 | -0.569 | -0.555 | -0.399 | -0.441 | -0.441 | -0.416 | -0.347 |
| One action drawn per shot | -0.293 | -0.527 | -0.415 | -0.337 | -0.415 | -0.415 | -0.390 | -0.329 |
| Most probable action | -0.109 | -0.270 | -0.142 | +0.047 | -0.175 | -0.204 | -0.146 | -0.008 |
| Best classical method | -0.264 | -0.432 | -0.370 | -0.314 | -0.329 | -0.287 | -0.284 | -0.214 |

Drawing an action adds random sampling error. It costs 0.22 at 3 qubits, where there are
only 360 shots, 0.04 to 0.14 at 5 to 8 qubits and 0.02 to 0.03 from 9 qubits on. Drawn
actions still beat every classical method from 5 to 12 qubits (p < 1e-4). The most
probable action is much worse, because it moves all shots of a bitstring the same way.

#### Outdated calibration (`calibration_noise_20`, `calibration_noise_50`)

Every error rate of the evaluated circuits is multiplied by a random factor of about 20%
or 50% (exp(sigma * N(0, 1)) with sigma 0.2 or 0.5), as if the calibration were measured
some time before the circuits ran. The models are not retrained.

| Method | sigma | 3 | 5 | 6 | 8 | 9 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|
| Shared scorer | 0 | -0.512 | -0.569 | -0.555 | -0.399 | -0.441 | -0.441 | -0.416 | -0.347 |
| | 0.2 | -0.506 | -0.578 | -0.554 | -0.406 | -0.436 | -0.442 | -0.423 | -0.311 |
| | 0.5 | -0.474 | -0.561 | -0.545 | -0.408 | -0.427 | -0.416 | -0.430 | -0.284 |
| MIX, fitted physical rate | 0 | -0.264 | -0.432 | -0.368 | -0.314 | -0.329 | -0.281 | -0.237 | -0.193 |
| | 0.2 | -0.257 | -0.427 | -0.375 | -0.316 | -0.327 | -0.284 | -0.233 | -0.177 |
| | 0.5 | -0.238 | -0.416 | -0.372 | -0.313 | -0.331 | -0.284 | -0.231 | -0.146 |

A 20% error in the calibration changes the shared scorer by less than 0.01 up to 12
qubits. A 50% error costs at most 0.04 there and 0.06 at 13 qubits, and the scorer still
beats every classical method from 3 to 12 qubits.

#### Radius

The radius is the largest number of bits one action can flip. The main models use
radius 2: keep the bitstring, flip one bit, or flip two bits.

| Radius | Shared scorer | MLP | Data |
|---|---|---|---|
| 1 | -0.669 | -0.662 | first 5-qubit dataset, one action drawn per shot, 3 seeds |
| 2 | -0.719 | -0.694 | same, 5 seeds |
| 3 | -0.729 | -0.689 | same, 3 seeds |

On dataset v4 (shared scorer, seed 0, 10 000 steps, validation):

| Radius | 3 | 5 | 6 | 8 | 9 | 11 | Mean | Training time |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.702 | -0.677 | -0.635 | -0.591 | -0.533 | -0.417 | -0.593 | 7 min |
| 3 | -0.694 | -0.692 | -0.648 | -0.572 | -0.517 | -0.406 | -0.588 | 17 min |

Radius 1 is clearly worse: flipping two bits at once is needed. Radius 3 is slightly better
at 5 and 6 qubits and slightly worse from 8 qubits on, and on average the difference is
smaller than the seed variation (0.008). There are two reasons why it does not help:

- At radius 2 every bitstring with ideal probability is already within reach: some
  measured shot is at most two flips away from it, at every size of dataset v5 (notebook
  01). A larger radius adds more actions to choose from, but no new bitstrings to reach.
- The number of actions grows quickly with the radius, and with it the time and memory
  of training and correction:

  | Qubits | Radius 1 | Radius 2 | Radius 3 |
  |---|---|---|---|
  | 5 | 6 | 16 | 26 |
  | 11 | 12 | 67 | 232 |
  | 13 | 14 | 92 | 378 |
  | 63 | 64 | 2 017 | 41 728 |
  | 112 | 113 | 6 329 | 234 249 |

A larger radius would matter only on the large Clifford circuits, where many wrong shots
differ from a correct output in more than two bits. Alone, the shared scorer raises the
probability of the correct outputs from 0.09 to 0.41 at 63 qubits and from 0.009 to 0.08
at 112. But there radius 3 would mean about 234 000 actions for every measured
bitstring. Applying a correction twice, as HAMMER twice does, reaches further at a much
lower cost.

#### Other settings

In the hyperparameter search on dataset v4, a learning rate of 3e-3, cosine decay,
batches of 256 circuits, a relative loss and wider networks all changed the
result by less than the seed variation (0.008) or made it worse. Training for 30 000
instead of 10 000 steps was the only clear gain. Applying the trained scorer twice
over-corrects. These results, and the tests with fewer shots, are in
[`results/v4/`](results/v4/) and [`results/experiments.md`](results/experiments.md).

## Limitations

- All data is simulated. The method has not been tried on a real quantum computer.
- Full noise simulation stops at 13 qubits. Larger circuits are Clifford circuits with
  approximated noise and only one or two correct outputs.
- One action flips at most two bits. On very large circuits many wrong shots are further
  away, and there HAMMER applied twice is better. Radius 3 would reach them, but needs
  about 234 000 actions per bitstring at 112 qubits (see [Radius](#radius)).
- A circuit family missing from training is corrected poorly, and QAOA not at all.
- The models are trained for 45 shots per bitstring. On dataset v4, models trained with
  92 160 shots did not work on circuits with 1 024 shots; a model trained on randomly
  reduced shot counts worked for both.
- The models need the calibration of the device, although an error of 50% in it costs
  little.

## Project stages

1. A first 5-qubit dataset ([`data/`](data/README.md)): classical methods, the first
   versions of both models and their ablations.
2. Dataset v4: circuits of five families on a simulated IBM device, the device
   information as model input, 3 to 13 qubits, HAMMER, confidence intervals and paired
   tests, all ablations and the hyperparameter search.
3. Clifford circuits of up to 112 qubits and corrections that use only the measured
   bitstrings.
4. Dataset v5 (45 shots per bitstring, stacked circuits, QAOA): every model, classical
   method and ablation repeated with the settings chosen on v4, and the test circuits
   evaluated once.

## Installation

```bash
git clone https://github.com/MunenNoKage/DEQUBIT.git && cd DEQUBIT
python -m venv .venv
.venv/Scripts/activate              # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
pre-commit install
```

`make setup` does the same in one step.

## Usage

```bash
python -m dequbit train --all                  # train every model with every seed
python -m dequbit train --model shared_scorer --seed 1
python -m dequbit evaluate                     # all methods on the validation circuits
python -m dequbit evaluate --split test        # all methods on the test circuits
python -m dequbit evaluate-clifford            # Clifford circuits of up to 112 qubits
python -m dequbit ablate no_circuit_context    # one ablation from ablation.variants
python -m dequbit --set actions.radius=1 train --model mlp   # change one config value
make data                                      # generate data_v5/, takes several hours
```

All paths, hyperparameters and the seed are in [`config/default.yaml`](config/default.yaml).
`make reproduce` trains every model with every seed and evaluates them. It takes about
three hours on a laptop GPU (RTX 4060) and much longer on a CPU. With
`training.device: auto` the GPU is used when PyTorch finds one; `requirements.txt`
installs the CPU version of PyTorch.

The same steps from Python:

```python
from dequbit.config import load_config
from dequbit.pipeline import evaluate_split, load_split, train_model

config = load_config()
validation = load_split(config, "validation", num_qubits=5)  # counts, ideal distributions, metadata
model, history = train_model(config, "shared_scorer", seed=0, num_qubits=None)  # all sizes
metrics, changes = evaluate_split(config, "validation")
```

The notebooks in [`notebooks/`](notebooks/README.md) explore the data and analyse the
results.

## Repository structure

```text
src/dequbit/
    config.py           reads config/default.yaml
    dataset.py          reads the .h5 files: shot counts, circuit metadata, device information
    features.py         model inputs
    actions.py          actions and corrected distributions
    models/             mlp, shared_scorer, per_qubit; build, save, load
    baselines.py        classical methods: oracle, thresholding, repolarizer, readout inversion,
                        MIX, linear map, HAMMER
    training.py         loss, training loop, early stopping
    metrics.py          L1, KL, L1 relative change, bootstrap intervals, Wilcoxon test
    evaluate.py         corrections and metrics of every method, figures
    sparse.py           corrections and metrics that use only the measured bitstrings
    pipeline.py         loading circuits, training, evaluation
    utils.py            seeds, logging, environment
    cli.py              python -m dequbit train | evaluate | evaluate-clifford | ablate
data2/                  generators of dataset v5 (fixed_data_generation.py), v4 (generation.py)
                        and the Clifford circuits (clifford_generation.py), description.md
data/                   generator and data card of the first 5-qubit dataset
data_v5/, data_clifford/  generated .h5 files, not in git
config/default.yaml     paths, hyperparameters, seed
tests/                  one test file per module
notebooks/              data exploration and analysis of the results
models/                 trained weights, not in git
results/                metrics_*.json, figures/, ablations/, experiments.md;
                        v4/ and qem5q/ for the earlier datasets
docs/                   CONTRIBUTING.md, proposal/, poster/, slides/
```

## Reproducibility

- Seed 42 is used for the oracle and the drawn actions. The learned models use the
  training seeds 0 to 4 (`evaluation.seeds`). Training, validation and test circuits are
  separate files generated with their own seeds.
- `make reproduce` (or `python -m dequbit train --all` and `python -m dequbit evaluate`)
  rebuilds [`results/metrics_validation.json`](results/metrics_validation.json). Running
  the evaluation twice gives identical numbers.
- The models were trained and evaluated with Python 3.13.7, NumPy 2.5.3 and PyTorch
  2.14.0 (CUDA 13.0) on an RTX 4060 laptop GPU under Windows 11. Every metrics file also
  stores the environment of its evaluation. Training on a CPU gives results that differ in
  the last digits.

## Development

```bash
flake8 src/ tests/ && black --check src/ tests/ && isort --check src/ tests/
black src/ tests/ && isort src/ tests/       # fix formatting
pytest
```

Pre-commit hooks run the same checks before every commit (`.pre-commit-config.yaml`).
Commit conventions are in [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md).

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
