"""
generate_data_v5.py — датасет для денойзингу шотів (FakeSherbrooke).

Зміни відносно v4:
  * кількість шотів залежить від N: shots = 45 * 2**N;
  * випадкові "цеглинки" прибрано; схема = стек з k однотипних "тасків",
    k рівномірно з TASK_RANGES[тип][N] (мінімум 1 => є схеми з одним таском);
    кожен таск генерується окремо (власний RNG, власні параметри);
  * QFT замінено на QAOA (MaxCut, p=1 на таск);
  * в метаданих num_bricks -> num_tasks.

Решта (шум, парування pair_shots, формат файлів, відновлення після збою)
без змін. Порядок бітів: колонка j шоту = логічний кубіт j;
індекс розподілу i має біт j = (i >> j) & 1.
Упаковка: np.packbits(axis=1); розпаковка: np.unpackbits(x, axis=1)[:, :N].

Запуск:
  python generate_data_v5.py --N 3 5 --splits val test
  python generate_data_v5.py --quick
  python generate_data_v5.py --N 11 --splits train
"""

import argparse
import json
import os
import time

import h5py
import numpy as np
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit import Gate
from qiskit.circuit.library import IQP, HiddenLinearFunction, PhaseEstimation
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator

FALLBACK_COUNT = 0

# ----------------------------------------------------------------------
# Конфігурація
# ----------------------------------------------------------------------
NUM_QUBITS_LIST = [3, 5, 6, 8, 9, 11]
# Більші N (лише для оцінки): підмножини нарощуються від найбільшої з NUM_QUBITS_LIST,
# тож підмножини NUM_QUBITS_LIST не змінюються.
LARGER_NUM_QUBITS = [12, 13]
CIRCUIT_TYPES = ["qaoa", "phase_estimation", "hlf", "bv", "iqp"]
SHOTS_PER_BITSTRING = 45


def shots_for(n):
    return SHOTS_PER_BITSTRING * (2**n)


TRAIN_COUNTS_PER_N = {3: 860, 5: 1430, 6: 1715, 8: 2285, 9: 2570, 11: 3140, 12: 3140, 13: 3140}
VAL_COUNT_PER_COMBO = 10
TEST_COUNT_PER_COMBO = 10

SEEDS = {
    "train": {"circuits": 42, "shots": 123},
    "val": {"circuits": 777, "shots": 778},
    "test": {"circuits": 9999, "shots": 10000},
}
SPLIT_ID = {"train": 0, "val": 1, "test": 2}

OPT_LEVEL = 1
MAX_TRANSPILE_TRIES = 8
VERIFY_EVERY = 100
VERIFY_SHOTS = 50000
VERIFY_TV_MAX = 0.2
OUTPUT_DIR = "data_v5"

# (мін, макс) кількість тасків у стеку; k ~ Uniform{lo..hi}
TASK_RANGES = {
    "bv": {
        3: (1, 5),
        5: (1, 6),
        6: (1, 6),
        8: (1, 5),
        9: (1, 5),
        11: (1, 4),
        12: (1, 4),
        13: (1, 4),
    },
    "hlf": {
        3: (1, 4),
        5: (1, 4),
        6: (1, 3),
        8: (1, 3),
        9: (1, 3),
        11: (1, 2),
        12: (1, 2),
        13: (1, 2),
    },
    "iqp": {
        3: (1, 4),
        5: (1, 3),
        6: (1, 3),
        8: (1, 2),
        9: (1, 2),
        11: (1, 2),
        12: (1, 2),
        13: (1, 2),
    },
    "qaoa": {
        3: (1, 4),
        5: (1, 3),
        6: (1, 3),
        8: (1, 3),
        9: (1, 2),
        11: (1, 2),
        12: (1, 2),
        13: (1, 2),
    },
    "phase_estimation": {
        3: (1, 3),
        5: (1, 2),
        6: (1, 2),
        8: (1, 1),
        9: (1, 1),
        11: (1, 1),
        12: (1, 1),
        13: (1, 1),
    },
}


# ----------------------------------------------------------------------
# Сіди (SeedSequence -> жодних перетинів між split/N/типом/номером/таском)
# ----------------------------------------------------------------------
def _ss(kind, split, n, ct_idx, i, extra=0):
    base = SEEDS[split]["circuits" if kind == "circuit" else "shots"]
    return np.random.SeedSequence([base, SPLIT_ID[split], n, ct_idx, i, extra])


def rng_for(kind, split, n, ct_idx, i, extra=0):
    return np.random.default_rng(_ss(kind, split, n, ct_idx, i, extra))


def int_seed(kind, split, n, ct_idx, i, extra=7):
    return int(_ss(kind, split, n, ct_idx, i, extra).generate_state(1)[0] % (2**31 - 1))


# ----------------------------------------------------------------------
# Допоміжне
# ----------------------------------------------------------------------
def all_bitstrings_table(n):
    idx = np.arange(2**n)
    return ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.uint8)


def idx_to_bits(idx, n):
    return ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.uint8)


def mem_to_idx(mem):
    return np.fromiter((int(s.replace(" ", ""), 2) for s in mem), dtype=np.int64, count=len(mem))


# ----------------------------------------------------------------------
# Підмножини кубітів Sherbrooke (вкладені 3 ⊂ 5 ⊂ 6 ⊂ 8 ⊂ 9 ⊂ 11)
# ----------------------------------------------------------------------
def _device_info(backend):
    target = backend.target
    g2 = None
    for name in target.operation_names:
        op = target.operation_from_name(name)
        if getattr(op, "num_qubits", 0) == 2:
            g2 = name
            break
    if g2 is None:
        raise RuntimeError("у target немає двокубітного гейта")

    directed = [tuple(e) for e in target[g2].keys()]
    nbrs = {}
    for a, b in directed:
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)

    def qscore(q):
        ro = 1.0
        try:
            e = target["measure"][(q,)].error
            ro = 1.0 if e is None else e
        except Exception:
            pass
        s = ro
        try:
            qp = target.qubit_properties[q]
            if qp.t1:
                s += 0.01 * (1e-4 / qp.t1)
            if qp.t2:
                s += 0.01 * (1e-4 / qp.t2)
        except Exception:
            pass
        return s

    def escore(a, b):
        for k in ((a, b), (b, a)):
            if k in target[g2]:
                e = target[g2][k].error
                return 1.0 if e is None else e
        return 1.0

    return directed, nbrs, qscore, escore, g2


def _greedy_subset(info, k, allowed=None):
    _, nbrs, qscore, escore, _ = info
    cand = set(allowed) if allowed is not None else set(nbrs)
    start = min(cand, key=qscore)
    sel = [start]
    frontier = (nbrs[start] & cand) - set(sel)
    while len(sel) < k and frontier:
        best, best_s = None, float("inf")
        for q in sorted(frontier):
            ns = [s for s in sel if s in nbrs[q]]
            s = qscore(q) + float(np.mean([escore(q, x) for x in ns]))
            if s < best_s:
                best, best_s = q, s
        sel.append(best)
        frontier |= nbrs[best] & cand
        frontier -= set(sel)
    if len(sel) != k:
        raise RuntimeError(f"не вдалося вибрати {k} зв'язних кубітів")
    return sel


def build_nested_subsets(backend):
    info = _device_info(backend)
    ordered = sorted(NUM_QUBITS_LIST, reverse=True)
    subsets = {ordered[0]: _greedy_subset(info, ordered[0])}
    for prev, nxt in zip(ordered, ordered[1:]):
        subsets[nxt] = _greedy_subset(info, nxt, allowed=subsets[prev])
    prev = ordered[0]
    for nxt in LARGER_NUM_QUBITS:
        subsets[nxt] = _grow_subset(info, subsets[prev], nxt)
        prev = nxt
    return subsets, info[0], info[4]


def _grow_subset(info, base, k):
    """Додає до зв'язної підмножини base сусідні кубіти тим самим жадібним правилом."""
    _, nbrs, qscore, escore, _ = info
    sel = list(base)
    frontier = set().union(*(nbrs[q] for q in sel)) - set(sel)
    while len(sel) < k and frontier:
        best, best_s = None, float("inf")
        for q in sorted(frontier):
            ns = [s for s in sel if s in nbrs[q]]
            s = qscore(q) + float(np.mean([escore(q, x) for x in ns]))
            if s < best_s:
                best, best_s = q, s
        sel.append(best)
        frontier |= nbrs[best]
        frontier -= set(sel)
    if len(sel) != k:
        raise RuntimeError(f"не вдалося вибрати {k} зв'язних кубітів")
    return sel


def calibration_of_subset(backend, subset, g2):
    """Калібрування вибраних кубітів зі знімка пристрою (індекс = позиція в subset)."""
    target, props = backend.target, backend.properties()
    k = len(subset)
    cal = {
        # P(виміряли 1 | підготували 0) та P(виміряли 0 | підготували 1)
        "readout_p01": np.array([props.qubit_property(q, "prob_meas1_prep0")[0] for q in subset]),
        "readout_p10": np.array([props.qubit_property(q, "prob_meas0_prep1")[0] for q in subset]),
        "t1": np.array([target.qubit_properties[q].t1 for q in subset]),
        "t2": np.array([target.qubit_properties[q].t2 for q in subset]),
        "error_1q": np.array([target["sx"][(q,)].error for q in subset]),
    }
    # помилка двокубітного гейта між позиціями a, b; 0 там, де з'єднання немає
    e2 = np.zeros((k, k))
    for a, qa in enumerate(subset):
        for b, qb in enumerate(subset):
            for key in ((qa, qb), (qb, qa)):
                if key in target[g2]:
                    e2[a, b] = target[g2][key].error
    cal["error_2q"] = e2
    return cal


def physical_gate_counts(qc_t, subset, n):
    """Гейти транспільованої схеми на кожному фізичному кубіті (за позицією в subset).

    rz на пристрої віртуальний і безпомилковий, тому не рахується.
    """
    pos = {q: i for i, q in enumerate(subset)}
    one = np.zeros(n, dtype=np.int32)
    two = np.zeros((n, n), dtype=np.int32)
    measured = np.full(n, -1, dtype=np.int32)  # measured[j] = позиція кубіта, виміряного в біт j
    for inst in qc_t.data:
        name = inst.operation.name
        qs = [pos[qc_t.find_bit(q).index] for q in inst.qubits]
        if name == "measure":
            measured[qc_t.find_bit(inst.clbits[0]).index] = qs[0]
        elif name in ("rz", "barrier", "delay"):
            continue
        elif len(qs) == 1:
            one[qs[0]] += 1
        elif len(qs) == 2:
            two[qs[0], qs[1]] += 1
            two[qs[1], qs[0]] += 1
    return one, two, measured


# ----------------------------------------------------------------------
# Таски (кожен викликається з власним rng і дає незалежні параметри)
# ----------------------------------------------------------------------
def _random_unitary_1q(rng):
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def _random_adjacency(n, rng):
    adj = np.zeros((n, n), dtype=int)
    order = rng.permutation(n)
    for i in range(1, n):
        a, b = order[i], order[rng.integers(0, i)]
        adj[a, b] = adj[b, a] = 1
    for _ in range(max(1, n // 3)):
        a, b = rng.choice(n, size=2, replace=False)
        adj[a, b] = adj[b, a] = 1
    return adj


def _make_qaoa(n, rng):
    """QAOA MaxCut, p=1: H -> RZZ(gamma_e) на ребрах -> RX(2*beta) мікшер."""
    adj = _random_adjacency(n, rng)
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
    for a in range(n):
        for b in range(a + 1, n):
            if adj[a, b]:
                qc.rzz(float(rng.uniform(0, 2 * np.pi)), a, b)
    for q in range(n):
        qc.rx(float(rng.uniform(0, np.pi)), q)
    return qc


def _make_pe(n, rng):
    u = QuantumCircuit(1)
    u.unitary(_random_unitary_1q(rng), 0)
    return PhaseEstimation(num_evaluation_qubits=n - 1, unitary=u)


def _make_hlf(n, rng):
    return HiddenLinearFunction(adjacency_matrix=_random_adjacency(n, rng))


def _make_bv(n, rng):
    secret = rng.integers(0, 2, size=n - 1)
    qc = QuantumCircuit(n)
    for q in range(n - 1):
        qc.h(q)
    qc.x(n - 1)
    qc.h(n - 1)
    for q in range(n - 1):
        if secret[q]:
            qc.cx(q, n - 1)
    for q in range(n - 1):
        qc.h(q)
    return qc


def _make_iqp(n, rng):
    return IQP(interactions=_random_adjacency(n, rng))


BUILDERS = {
    "qaoa": _make_qaoa,
    "phase_estimation": _make_pe,
    "hlf": _make_hlf,
    "bv": _make_bv,
    "iqp": _make_iqp,
}


def build_circuit(ct, n, split, ct_idx, i):
    """Стек k незалежно згенерованих тасків одного типу."""
    lo, hi = TASK_RANGES[ct][n]
    k = int(rng_for("circuit", split, n, ct_idx, i, extra=0).integers(lo, hi + 1))
    qc = QuantumCircuit(n)
    for t in range(k):
        rng_t = rng_for("circuit", split, n, ct_idx, i, extra=100 + t)
        qc.compose(BUILDERS[ct](n, rng_t), inplace=True)
    return qc, k


# ----------------------------------------------------------------------
# Транспіляція та парування
# ----------------------------------------------------------------------
def _transpile_on_subgraph(qm, backend, subset, seed0):
    """Гарантовано всередині підмножини: транспайлер бачить лише її кубіти."""
    sub = list(subset)
    pos = {q: i for i, q in enumerate(sub)}
    target = backend.target
    g2 = next(
        nm
        for nm in target.operation_names
        if getattr(target.operation_from_name(nm), "num_qubits", 0) == 2
    )
    edges = [[pos[a], pos[b]] for (a, b) in target[g2].keys() if a in pos and b in pos]
    basis = [
        nm for nm in target.operation_names if isinstance(target.operation_from_name(nm), Gate)
    ]
    qc_s = transpile(
        qm,
        coupling_map=CouplingMap(edges),
        basis_gates=basis,
        optimization_level=OPT_LEVEL,
        initial_layout=list(range(len(sub))),
        seed_transpiler=seed0,
    )
    full = QuantumCircuit(backend.num_qubits, qm.num_clbits)
    full.compose(qc_s, qubits=sub, clbits=list(range(qm.num_clbits)), inplace=True)
    return full


def transpile_in_subset(qm, backend, subset, seed0):
    global FALLBACK_COUNT
    allowed = set(subset)
    try:
        for t in range(MAX_TRANSPILE_TRIES):
            qc_t = transpile(
                qm,
                backend=backend,
                initial_layout=subset,
                optimization_level=OPT_LEVEL,
                seed_transpiler=seed0 + t,
            )
            used = {qc_t.find_bit(q).index for inst in qc_t.data for q in inst.qubits}
            if used <= allowed:
                return qc_t
        raise RuntimeError("роутинг виходить за межі підмножини кубітів")
    except RuntimeError:
        FALLBACK_COUNT += 1
        return _transpile_on_subgraph(qm, backend, subset, seed0)


def pair_shots(clean_idx, noisy_idx, n, rng):
    """Емпіричне максимальне зчеплення двох незалежних наборів шотів."""
    size = 2**n
    cc = np.bincount(clean_idx, minlength=size)
    nc = np.bincount(noisy_idx, minlength=size)
    keep = np.minimum(cc, nc)
    v = np.arange(size)

    same = np.repeat(v, keep)
    ex_c = np.repeat(v, cc - keep)
    ex_n = np.repeat(v, nc - keep)
    rng.shuffle(ex_n)

    clean_p = np.concatenate([same, ex_c])
    noisy_p = np.concatenate([same, ex_n])
    perm = rng.permutation(len(clean_p))
    return clean_p[perm], noisy_p[perm], len(same) / len(clean_p)


def process_circuit(
    qc, n, subset, backend, sim_clean, sim_noisy, shots, seed_sim, seed_tr, rng, verify
):
    qc_log = transpile(qc, basis_gates=["u", "cx"], optimization_level=0)
    p_clean = Statevector(qc_log).probabilities()
    p_clean = np.asarray(p_clean, dtype=np.float64)
    p_clean /= p_clean.sum()

    qm = qc.copy()
    qm.measure_all()

    qm_clean = qc_log.copy()
    qm_clean.measure_all()
    clean_mem = (
        sim_clean.run(qm_clean, shots=shots, memory=True, seed_simulator=seed_sim)
        .result()
        .get_memory()
    )

    qc_t = transpile_in_subset(qm, backend, subset, seed_tr)
    noisy_mem = (
        sim_noisy.run(qc_t, shots=shots, memory=True, seed_simulator=seed_sim + 1)
        .result()
        .get_memory()
    )

    if verify:
        cnt = (
            sim_clean.run(qc_t, shots=VERIFY_SHOTS, seed_simulator=seed_sim + 2)
            .result()
            .get_counts()
        )
        emp = np.zeros(2**n)
        for s, c in cnt.items():
            emp[int(s.replace(" ", ""), 2)] += c
        emp /= emp.sum()
        tv = 0.5 * np.abs(emp - p_clean).sum()
        assert tv < VERIFY_TV_MAX, f"транспільована схема не збігається з логічною (TV={tv:.3f})"

    c_idx, n_idx = mem_to_idx(clean_mem), mem_to_idx(noisy_mem)
    c_p, n_p, frac_same = pair_shots(c_idx, n_idx, n, rng)
    return (idx_to_bits(c_p, n), idx_to_bits(n_p, n), p_clean, frac_same, qc_log, qc_t)


# ----------------------------------------------------------------------
# Запис (split, N) -> clean_*.h5 + noisy_*.h5 (з відновленням після збою)
# ----------------------------------------------------------------------
def _init_file(f, kind, split, n, total, shots, subset, directed, calibration):
    f.attrs.update(
        num_qubits=n,
        num_circuits=total,
        num_shots=shots,
        split=split,
        kind=kind,
        pairing="empirical_max_coupling",
        seed_circuits=SEEDS[split]["circuits"],
        seed_shots=SEEDS[split]["shots"],
        opt_level=OPT_LEVEL,
        complete=False,
        bit_order="column j = qubit j; index bit j = (i>>j)&1",
    )
    f.create_dataset("all_bitstrings", data=all_bitstrings_table(n))
    ng = f.create_group("noise_model")
    ng.attrs["source"] = "FakeSherbrooke via AerSimulator.from_backend (density_matrix)"
    ng.create_dataset("subset_qubits", data=np.array(subset, dtype=np.int32))
    sub = set(subset)
    ng.create_dataset(
        "coupling_map_directed",
        data=np.array([[a, b] for a, b in directed if a in sub and b in sub], dtype=np.int32),
    )
    for name, values in calibration.items():
        ng.create_dataset(name, data=values.astype(np.float64))


def write_split_for_n(
    split, n, counts_per_type, shots, backend, subset, directed, calibration, sim_clean, sim_noisy
):
    cpath = os.path.join(OUTPUT_DIR, f"clean_{split}_N{n}.h5")
    npath = os.path.join(OUTPUT_DIR, f"noisy_{split}_N{n}.h5")
    total = sum(counts_per_type.values())

    if os.path.exists(cpath) and os.path.exists(npath):
        try:
            with h5py.File(cpath, "r") as a, h5py.File(npath, "r") as b:
                if bool(a.attrs.get("complete")) and bool(b.attrs.get("complete")):
                    print(f"  skip {split} N={n} (готово)")
                    return
        except OSError:
            pass

    fresh = not (os.path.exists(cpath) and os.path.exists(npath))
    mode = "w" if fresh else "a"
    with h5py.File(cpath, mode) as fc, h5py.File(npath, mode) as fn:
        if fresh:
            _init_file(fc, "clean", split, n, total, shots, subset, directed, calibration)
            _init_file(fn, "noisy", split, n, total, shots, subset, directed, calibration)
            for g in ("probs", "clean_bitstrings", "qasm", "meta_json"):
                fc.create_group(g)
            for g in ("probs", "noisy_bitstrings", "qasm"):
                fn.create_group(g)
            fc["clean_bitstrings"].attrs.update(packed=True, bits_per_shot=n)
            fn["noisy_bitstrings"].attrs.update(packed=True, bits_per_shot=n)

        done = set(fc["meta_json"].keys()) if "meta_json" in fc else set()
        t0 = time.perf_counter()
        cid = 0
        for ct_idx, ct in enumerate(CIRCUIT_TYPES):
            for i in range(counts_per_type.get(ct, 0)):
                key = f"circuit_{cid:05d}"
                cid_now, cid = cid, cid + 1
                if key in done:
                    continue
                for grp, f in (
                    ("probs", fc),
                    ("clean_bitstrings", fc),
                    ("qasm", fc),
                    ("probs", fn),
                    ("noisy_bitstrings", fn),
                    ("qasm", fn),
                ):
                    if key in f[grp]:
                        del f[grp][key]

                qc, nt = build_circuit(ct, n, split, ct_idx, i)
                sh_c, sh_n, p_c, frac_same, qc_log, qc_t = process_circuit(
                    qc,
                    n,
                    subset,
                    backend,
                    sim_clean,
                    sim_noisy,
                    shots,
                    int_seed("shots", split, n, ct_idx, i),
                    int_seed("circuit", split, n, ct_idx, i),
                    rng_for("shots", split, n, ct_idx, i),
                    verify=(cid_now % VERIFY_EVERY == 0),
                )

                q = qasm2.dumps(qc_log)
                one_q, two_q, measured = physical_gate_counts(qc_t, subset, n)
                fn["noisy_bitstrings"].create_dataset(key, data=np.packbits(sh_n, axis=1))
                fn["probs"].create_dataset(key, data=p_c.astype(np.float32), compression="gzip")
                fn["qasm"].create_dataset(key, data=np.bytes_(q))
                fc["clean_bitstrings"].create_dataset(key, data=np.packbits(sh_c, axis=1))
                fc["probs"].create_dataset(key, data=p_c.astype(np.float32), compression="gzip")
                fc["qasm"].create_dataset(key, data=np.bytes_(q))
                meta = dict(
                    num_tasks=nt,
                    circuit_type=ct,
                    num_gates_logical=int(qc_log.size()),
                    num_gates_physical=int(qc_t.size()),
                    depth_logical=int(qc_log.depth()),
                    depth_physical=int(qc_t.depth()),
                    frac_same=float(frac_same),
                    gates_1q_per_qubit=one_q.tolist(),
                    gates_2q_per_pair=two_q.tolist(),
                    measured_qubit=measured.tolist(),
                )
                fc["meta_json"].create_dataset(key, data=np.bytes_(json.dumps(meta)))

                if (cid_now + 1) % 50 == 0:
                    fc.flush()
                    fn.flush()
                    el = time.perf_counter() - t0
                    print(
                        f"  [{split} N={n}] {cid_now + 1}/{total}  "
                        f"({el:.0f}s, frac_same={frac_same:.3f})",
                        flush=True,
                    )

        keys = [f"circuit_{c:05d}" for c in range(total)]
        metas = [json.loads(bytes(fc["meta_json"][k][()]).decode()) for k in keys]
        for f in (fc, fn):
            if "circuit_meta" in f:
                del f["circuit_meta"]
            m = f.create_group("circuit_meta")
            for name in [
                "num_tasks",
                "num_gates_logical",
                "num_gates_physical",
                "depth_logical",
                "depth_physical",
            ]:
                m.create_dataset(name, data=np.array([d[name] for d in metas], dtype=np.int32))
            for name in ["gates_1q_per_qubit", "gates_2q_per_pair", "measured_qubit"]:
                m.create_dataset(name, data=np.array([d[name] for d in metas], dtype=np.int32))
            m.create_dataset(
                "frac_same", data=np.array([d["frac_same"] for d in metas], dtype=np.float32)
            )
            m.create_dataset(
                "circuit_type",
                data=np.array([d["circuit_type"] for d in metas], dtype=object),
                dtype=h5py.string_dtype(),
            )
        del fc["meta_json"]
        fc.attrs["complete"] = True
        fn.attrs["complete"] = True


# ----------------------------------------------------------------------
def main():
    global OUTPUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="*", default=NUM_QUBITS_LIST)
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument(
        "--types",
        nargs="*",
        default=CIRCUIT_TYPES,
        choices=CIRCUIT_TYPES,
        help="типи схем (сіди інших типів не змінюються)",
    )
    ap.add_argument(
        "--shots",
        type=int,
        default=None,
        help="фіксована кількість шотів для всіх N (за замовч. 45*2**N)",
    )
    ap.add_argument("--out", default=OUTPUT_DIR)
    ap.add_argument(
        "--train-scale", type=float, default=1.0, help="множник на кількість train-схем (для проб)"
    )
    ap.add_argument("--val-count", type=int, default=VAL_COUNT_PER_COMBO)
    ap.add_argument("--test-count", type=int, default=TEST_COUNT_PER_COMBO)
    ap.add_argument(
        "--quick",
        action="store_true",
        help="швидка проба: 2 схеми на тип, 4096 шотів, окремий каталог",
    )
    args = ap.parse_args()

    OUTPUT_DIR = args.out
    if args.quick:
        OUTPUT_DIR = "data_v5_quick"
        args.shots = 4096
        args.val_count = args.test_count = 2
        args.train_scale = 0.0
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    from qiskit_ibm_runtime.fake_provider import FakeSherbrooke

    backend = FakeSherbrooke()
    subsets, directed, g2 = build_nested_subsets(backend)
    for n in sorted(subsets):
        print(f"N={n}: {subsets[n]}")

    sim_noisy = AerSimulator.from_backend(backend, method="density_matrix")
    sim_clean = AerSimulator(method="statevector")

    for split in args.splits:
        for n in args.N:
            if split == "train":
                c = TRAIN_COUNTS_PER_N[n]
                c = (
                    max(2, int(round(c * args.train_scale)))
                    if args.quick
                    else int(round(c * args.train_scale))
                )
            else:
                c = args.val_count if split == "val" else args.test_count
            if c <= 0:
                continue
            shots = args.shots if args.shots is not None else shots_for(n)
            cpt = {ct: c for ct in args.types}
            print(f"== {split} N={n}: {c} схем/тип, {shots} шотів ==", flush=True)
            write_split_for_n(
                split,
                n,
                cpt,
                shots,
                backend,
                subsets[n],
                directed,
                calibration_of_subset(backend, subsets[n], g2),
                sim_clean,
                sim_noisy,
            )
    print("Готово:", OUTPUT_DIR, "| fallback-транспіляцій:", FALLBACK_COUNT)


if __name__ == "__main__":
    main()
