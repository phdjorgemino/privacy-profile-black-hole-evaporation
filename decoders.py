#!/usr/bin/env python3
"""Efficient adversaries after the Page time: Yoshida--Yao (probabilistic) and Yoshida--Kitaev
(deterministic, one round of amplitude amplification) decoders in the Hayden--Preskill circuit.

Registers (16 qubits): R | A | B(6) | B'(6) | A' | R'.  A is a one-qubit message maximally entangled with
the reference R; the old black hole B is maximally entangled with early radiation B' (held by the
adversary); A'R' is the adversary's own Bell pair.  U (Haar on AB) acts on AB, U* on A'B'.  The adversary
collects d qubits D of the output of AB (d = 1..7) and projects D D' onto Phi+.

Reported per d (exact statevector, N Haar instances):
  YY : p_succ, F_cond (Bell fidelity of RR' given success), and the distinguishing advantage
       Adv = P(guess correct) - P(guess wrong) for two orthogonal messages |0>,|1>, with the strategy
       "on success output the Z outcome of R', on failure guess at random".  Adv is the value of
       Tr[Lambda(E(0) - E(1))] for an efficiently implementable Lambda, hence a lower bound on the
       computationally restricted privacy profile delta^comp(0).
  YK : the same after k = 1 Grover iteration G = -Q (1 - 2P), where P is the Bell projector on D D'
       and Q = U*_{A'B'} (2 Phi_{A'R'} - 1) U*^T_{A'B'} acts only on the adversary's registers.
       The number of U* applications is 1 (YY) and 3 (YK, k=1).
Checks: probabilities in [0,1]; YY identity p_succ * F_cond = 1/4 (d_A = 2) for every instance and d.
"""
from __future__ import annotations
import argparse, csv, json, platform, time
from pathlib import Path
import numpy as np

MASTER_SEED = 20261201
NB = 6
R, A = 0, 1
B = list(range(2, 2 + NB)); BP = list(range(2 + NB, 2 + 2 * NB))
AP, RP = 2 + 2 * NB, 3 + 2 * NB
NTOT = 4 + 2 * NB
N_INSTANCES = 64

def haar(d, rng):
    z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / np.sqrt(2)
    q, r = np.linalg.qr(z); return q * (np.diag(r) / np.abs(np.diag(r)))

def apply_group(psi, U, axes):
    perm = list(axes) + [a for a in range(psi.ndim) if a not in axes]
    inv = np.argsort(perm)
    mat = np.transpose(psi, perm).reshape(2 ** len(axes), -1)
    return np.transpose((U @ mat).reshape((2,) * psi.ndim), inv)

def initial_state():
    bell = np.array([[1, 0], [0, 1]], complex) / np.sqrt(2)
    t = bell
    for _ in range(NB + 1):
        t = np.tensordot(t, bell, axes=0)
    names = [R, A]
    for i in range(NB):
        names += [B[i], BP[i]]
    names += [AP, RP]
    return np.transpose(t, np.argsort(names))

def bell_projector_apply(psi, pairs):
    """P psi for P = prod_k |Phi+><Phi+|_{a_k b_k} (keeps all axes)."""
    out = psi
    for a, b in pairs:
        perm = [a, b] + [x for x in range(out.ndim) if x not in (a, b)]
        inv = np.argsort(perm)
        m = np.transpose(out, perm)
        amp = (m[0, 0] + m[1, 1]) / np.sqrt(2)
        new = np.zeros_like(m)
        new[0, 0] = amp / np.sqrt(2); new[1, 1] = amp / np.sqrt(2)
        out = np.transpose(new, inv)
    return out

def stats(psi_good):
    """p(succ), Bell fidelity of RR' given success, and joint Z statistics of (R, R') on success."""
    p = float(np.vdot(psi_good, psi_good).real)
    if p < 1e-15:
        return p, 0.0, np.zeros((2, 2))
    perm = [R, RP] + [x for x in range(psi_good.ndim) if x not in (R, RP)]
    m = np.transpose(psi_good, perm).reshape(2, 2, -1) / np.sqrt(p)
    bell = (m[0, 0] + m[1, 1]) / np.sqrt(2)
    F = float(np.vdot(bell, bell).real)
    joint = np.array([[float(np.vdot(m[x, y], m[x, y]).real) for y in (0, 1)] for x in (0, 1)]) * p
    return p, F, joint

def advantage(joint, p):
    """Messages x prepared on A <=> Z outcome x on R (prob 1/2 each).  P(succ, R'=y | x) = 2 joint[x,y]."""
    pc = 0.0
    for x in (0, 1):
        ps_x = 2 * joint[x].sum()
        pc += 0.5 * (2 * joint[x, x] + 0.5 * (1 - ps_x))
    return 2 * pc - 1

def run(out_dir: Path, n_inst: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(MASTER_SEED).spawn(n_inst)
    ds = np.arange(1, NB + 2)
    outs = [A] + B; mirror = [AP] + BP
    phi = np.array([1, 0, 0, 1], complex) / np.sqrt(2)
    refl_AR = 2 * np.outer(phi, phi.conj()) - np.eye(4)
    rows = []; t0 = time.time()
    for inst in range(n_inst):
        rng = np.random.default_rng(seeds[inst])
        U = haar(2 ** (NB + 1), rng)
        psi0 = apply_group(apply_group(initial_state(), U, [A] + B), U.conj(), [AP] + BP)
        for d in ds:
            pairs = list(zip(outs[:d], mirror[:d]))
            good0 = bell_projector_apply(psi0, pairs)
            p0, F0, j0 = stats(good0)
            adv0 = advantage(j0, p0)
            assert abs(p0 * F0 - 0.25) < 1e-10, 'YY identity p*F = 1/4 failed'
            # one Grover iteration: psi1 = -Q (psi0 - 2 P psi0)
            x = psi0 - 2 * good0
            x = apply_group(x, U.T, [AP] + BP)                 # U*^dag = U^T
            x = apply_group(x, refl_AR, [AP, RP])
            x = -apply_group(x, U.conj(), [AP] + BP)
            good1 = bell_projector_apply(x, pairs)
            p1, F1, j1 = stats(good1)
            adv1 = advantage(j1, p1)
            for v in (p0, F0, p1, F1):
                assert -1e-10 <= v <= 1 + 1e-10
            rows.append(dict(instance=inst, d=int(d), yy_p=p0, yy_F=F0, yy_adv=adv0,
                             yk_p=p1, yk_F=F1, yk_adv=adv1, yk_pF=p1 * F1))
        if (inst + 1) % 16 == 0:
            print(f'[decoders] {inst+1}/{n_inst} ({time.time()-t0:.0f}s)', flush=True)
    with (out_dir / 'decoders.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    meta = dict(master_seed=MASTER_SEED, instances=n_inst, nb=NB, python=platform.python_version(), numpy=np.__version__,
                unitary_applications=dict(YY=1, YK_k1=3),
                checks='YY p*F=1/4 per instance and d; probabilities in [0,1]')
    (out_dir / 'decoders_metadata.json').write_text(json.dumps(meta, indent=2))
    import collections
    agg = collections.defaultdict(list)
    for r in rows:
        agg[r['d']].append(r)
    for d in ds:
        a = agg[int(d)]
        f = lambda k: np.median([r[k] for r in a])
        print(f'd={d}: YY p={f("yy_p"):.4f} F={f("yy_F"):.4f} adv={f("yy_adv"):.4f} | YK p={f("yk_p"):.4f} F={f("yk_F"):.4f} adv={f("yk_adv"):.4f} pF={f("yk_pF"):.4f}')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'data')
    ap.add_argument('--instances', type=int, default=N_INSTANCES)
    a = ap.parse_args()
    run(a.output_dir.resolve(), a.instances)
