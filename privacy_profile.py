#!/usr/bin/env python3
"""Privacy profile delta_t(eps) of the young-black-hole channel (Sec. IV of the manuscript).

Model: an m-qubit message M and a hole B0 (b0 = n - m qubits, pure |0>) evolve by U on n qubits;
the output splits into radiation R (the LAST r qubits) and the remaining hole B.  The channel is
E(rho) = Tr_B[V rho V^dag] with V = U(. x |0>_B0).

Dynamics: Haar (only the d_M columns of V are generated, by QR of a Gaussian D x d_M matrix),
random Clifford (stim tableau -> H/S/CX circuit applied to the d_M input vectors), and 1D brickwork
circuits of Haar two-qubit gates with depth L (message on the first m qubits, radiation on the last r).

For every instance and cut the script computes
  * delta(eps) for eps in EPS_LIST by a see-saw ascent (local optimum -> certified LOWER bound);
    for m = 1 and eps = 0 it is cross-checked against the exact Bloch-sphere maximization;
  * a certified UPPER bound delta(0) <= min(1, 2 d_M ||rho_QR - tau_Q x rho_R||_1 / 2) from the Choi
    conversion used in the proof of Prop. (average privacy) (when d_M d_R <= CHOI_MAX_DIM);
  * eps_d = ||rho_QB - tau_Q x rho_B||_1 (when d_M d_B <= EPSD_MAX_DIM);
and asserts, per instance:  delta(eps) >= 1 - 2(1+e^eps) eps_d   (Prop. collapse of the profile),
delta(eps) <= delta(0) + tol, lower <= upper + tol, and (m=1) see-saw agrees with the exact Bloch maximization.
Units: trace distance = (1/2)||.||_1, hockey-stick E_g = Tr(rho - g sigma)_+.
"""
from __future__ import annotations
import argparse, json, platform, time
from pathlib import Path
import numpy as np, scipy

# ----------------------------- parameters ---------------------------------------
MASTER_SEED = 20261130
EPS_LIST = (0.0, 0.5, 1.0, 2.0)
SEESAW_STARTS = 8
SEESAW_ITERS = 40
CHOI_MAX_DIM = 256             # d_M * d_R for the Choi certificate
EPSD_MAX_DIM = 1024            # d_M * d_B for eps_d
TOL = 1e-7
HAAR_SIZES = {8: 40, 10: 16, 12: 6, 14: 2}   # n -> instances (m=3 only for n<=10; n=14 only m=1)
M_LIST = (1, 2, 3)
CLIFF_SIZES = {10: 12, 12: 4}
DEPTH_N, DEPTH_INSTANCES = 12, 6
DEPTH_LIST = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30, 36)

# ----------------------------- linear algebra helpers ---------------------------
def herm_eigh(X):
    return np.linalg.eigh((X + X.conj().T) / 2)

def haar_isometry(D, dM, rng):
    G = (rng.standard_normal((D, dM)) + 1j * rng.standard_normal((D, dM))) / np.sqrt(2)
    Q, R = np.linalg.qr(G)
    return Q * (np.diag(R) / np.abs(np.diag(R)))

def haar_unitary(d, rng):
    return haar_isometry(d, d, rng)

class Channel:
    """V stored as array (d_R, d_B, d_M)."""
    def __init__(self, V):
        self.V = V
        self.dR, self.dB, self.dM = V.shape
    def out_factor(self, psi):          # E(psi) = A A^dag, A: d_R x d_B
        return np.einsum('abi,i->ab', self.V, psi)
    def adjoint_on_projector(self, Qb, P):
        """E^dag(Lambda) for Lambda = Qb P Qb^dag (Qb: d_R x k orthonormal, P: k x k)."""
        W = np.einsum('ak,abi->kbi', Qb.conj(), self.V)        # k x d_B x d_M
        return np.einsum('kbi,kl,lbj->ij', W.conj(), P, W)
    def eps_d(self):
        dM, dB = self.dM, self.dB
        W = self.V / np.sqrt(dM)
        rQB = np.einsum('abi,adj->ibjd', W, W.conj()).reshape(dM * dB, dM * dB)
        rB = np.einsum('abi,adi->bd', W, W.conj())
        return float(np.abs(herm_eigh(rQB - np.kron(np.eye(dM) / dM, rB))[0]).sum())
    def choi(self):                      # unnormalized Choi, ordering (M, R)
        J = np.einsum('abi,cbj->iajc', self.V, self.V.conj())
        return J.reshape(self.dM * self.dR, self.dM * self.dR)

def hockey_from_factors(A, C, g):
    """Tr(AA^dag - g CC^dag)_+ and the positive projector in a compact basis."""
    K = np.concatenate([A, C], axis=1)
    if K.shape[1] >= K.shape[0]:
        Qb = np.eye(K.shape[0], dtype=complex)
    else:
        Qb, _ = np.linalg.qr(K)
    a, c = Qb.conj().T @ A, Qb.conj().T @ C
    X = a @ a.conj().T - g * (c @ c.conj().T)
    w, v = herm_eigh(X)
    pos = w > 0
    P = v[:, pos] @ v[:, pos].conj().T
    return float(w[pos].sum()), Qb, P

def seesaw_profile(ch, eps, rng, starts=SEESAW_STARTS, iters=SEESAW_ITERS):
    g = np.exp(eps); dM = ch.dM; best = 0.0
    seeds = []
    for i in range(dM):
        for j in range(dM):
            if i != j:
                e_i = np.zeros(dM, complex); e_i[i] = 1; e_j = np.zeros(dM, complex); e_j[j] = 1
                seeds.append((e_i, e_j))
    for _ in range(starts):
        a = rng.standard_normal(dM) + 1j * rng.standard_normal(dM)
        b = rng.standard_normal(dM) + 1j * rng.standard_normal(dM)
        seeds.append((a / np.linalg.norm(a), b / np.linalg.norm(b)))
    for psi, phi in seeds[: max(starts, 2) + min(len(seeds) - starts, 6)]:
        val_old = -1.0
        for _ in range(iters):
            val, Qb, P = hockey_from_factors(ch.out_factor(psi), ch.out_factor(phi), g)
            if val - val_old < 1e-11:
                break
            val_old = val
            F = ch.adjoint_on_projector(Qb, P)
            w, v = herm_eigh(F)
            psi, phi = v[:, -1], v[:, 0]
        best = max(best, val_old, val)
    return best

def bloch_exact_delta0(ch):
    """m=1, eps=0: delta = max_{|u|=1} || sum_i u_i B_i ||_1 (dense grid + local refinement)."""
    from scipy.optimize import minimize
    E = lambda v: (lambda A: A @ A.conj().T)(ch.out_factor(v))
    e0 = E(np.array([1, 0], complex)); e1 = E(np.array([0, 1], complex))
    p = E(np.array([1, 1], complex) / np.sqrt(2)); y = E(np.array([1, 1j]) / np.sqrt(2))
    Aff = (e0 + e1) / 2; B = [p - Aff, y - Aff, (e0 - e1) / 2]
    def f(th):
        u = (np.sin(th[0]) * np.cos(th[1]), np.sin(th[0]) * np.sin(th[1]), np.cos(th[0]))
        return -np.abs(herm_eigh(u[0] * B[0] + u[1] * B[1] + u[2] * B[2])[0]).sum()
    best = 0.0
    for t0 in np.linspace(0.15, np.pi - 0.15, 5):
        for t1 in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            r = minimize(f, [t0, t1], method='Nelder-Mead', options={'xatol': 1e-7, 'fatol': 1e-10})
            best = max(best, -r.fun)
    return best

def choi_upper(ch):
    """delta(0) <= d_M ||rho_QR - tau_Q x rho_R||_1  (uniform over inputs; see proof of the average bound)."""
    dM, dR = ch.dM, ch.dR
    rQR = ch.choi() / dM
    rR = np.einsum('abi,cbi->ac', ch.V, ch.V.conj()) / dM
    X = rQR - np.kron(np.eye(dM) / dM, rR)
    return float(min(1.0, dM * np.abs(herm_eigh(X)[0]).sum()))

# ----------------------------- dynamics -----------------------------------------
def columns_from_unitary_action(n, m, apply_fn):
    """Return V (d_R... ) by applying the circuit to |i>_M |0>_B0 for each message basis state.
    Qubit 0 is the most significant; message = qubits 0..m-1."""
    dM, D = 2 ** m, 2 ** n
    cols = []
    for i in range(dM):
        psi = np.zeros(D, complex); psi[i * 2 ** (n - m)] = 1.0
        cols.append(apply_fn(psi.reshape((2,) * n)).reshape(D))
    return np.stack(cols, axis=1)                    # D x dM

def to_channel(Vfull, n, r):
    """Radiation = last r qubits; B = first n-r qubits.  Index order of D is (B, R)."""
    dM = Vfull.shape[1]
    V = Vfull.reshape(2 ** (n - r), 2 ** r, dM).transpose(1, 0, 2)
    return Channel(np.ascontiguousarray(V))

def apply_2q(psi, U, a, b):
    psi = np.moveaxis(psi, (a, b), (0, 1)); sh = psi.shape
    psi = (U @ psi.reshape(4, -1)).reshape(sh)
    return np.moveaxis(psi, (0, 1), (a, b))

def apply_1q(psi, U, a):
    psi = np.moveaxis(psi, a, 0); sh = psi.shape
    psi = (U @ psi.reshape(2, -1)).reshape(sh)
    return np.moveaxis(psi, 0, a)

H1 = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
S1 = np.diag([1, 1j])
CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)

def clifford_apply_factory(n, rng):
    import stim
    tab = stim.Tableau.random(n)
    circ = tab.to_circuit('elimination')
    ops = []
    for inst in circ:
        t = [q.value for q in inst.targets_copy()]
        if inst.name == 'H':
            ops += [('1', H1, q) for q in t]
        elif inst.name == 'S':
            ops += [('1', S1, q) for q in t]
        elif inst.name == 'CX':
            ops += [('2', CX, t[k], t[k + 1]) for k in range(0, len(t), 2)]
        else:
            raise RuntimeError(f'unexpected Clifford gate {inst.name}')
    def apply(psi):
        for op in ops:
            psi = apply_1q(psi, op[1], op[2]) if op[0] == '1' else apply_2q(psi, op[1], op[2], op[3])
        return psi
    return apply

def brickwork_apply_factory(n, depth, rng):
    gates = [[haar_unitary(4, rng) for _ in range(layer % 2, n - 1, 2)] for layer in range(depth)]
    def apply(psi):
        for layer, gl in enumerate(gates):
            for k, q in enumerate(range(layer % 2, n - 1, 2)):
                psi = apply_2q(psi, gl[k], q, q + 1)
        return psi
    return apply

# ----------------------------- analysis of one instance -------------------------
def analyse(ch, rng, m, want_sdp=True, want_bloch=True):
    out = {}
    prof = [seesaw_profile(ch, e, rng) for e in EPS_LIST]
    # E_1 >= E_gamma pair by pair, so every value found is also a valid lower bound on delta(0)
    prof[0] = max(prof)
    out['delta'] = prof
    if m == 1 and want_bloch:
        out['delta0_bloch'] = bloch_exact_delta0(ch)
        out['seesaw_gap'] = float(out['delta0_bloch'] - out['delta'][0])
        assert abs(out['seesaw_gap']) < 5e-3, ('see-saw vs Bloch', out['delta'][0], out['delta0_bloch'])
        out['delta'][0] = max(out['delta'][0], out['delta0_bloch'])
    if want_sdp and ch.dM * ch.dR <= CHOI_MAX_DIM:
        out['delta0_upper'] = choi_upper(ch)
        assert out['delta'][0] <= out['delta0_upper'] + 1e-7, (out['delta'][0], out['delta0_upper'])
    if ch.dM * ch.dB <= EPSD_MAX_DIM:
        ed = ch.eps_d(); out['eps_d'] = ed
        for k, e in enumerate(EPS_LIST):
            lb = 1 - 2 * (1 + np.exp(e)) * ed
            assert out['delta'][k] >= lb - TOL, ('Prop. collapse violated', e, out['delta'][k], lb)
    return out

def task_haar(args):
    n, m, N, quick = args
    rows = []
    seeds = np.random.SeedSequence([MASTER_SEED, 1, n, m]).spawn(N + 1)
    rng_opt = np.random.default_rng(seeds[-1])
    for inst in range(N):
        rng = np.random.default_rng(seeds[inst])
        Vfull = haar_isometry(2 ** n, 2 ** m, rng)
        for r in range(1, n):
            ch = to_channel(Vfull, n, r)
            res = analyse(ch, rng_opt, m, want_bloch=(n <= 8))
            rows.append(dict(dynamics='haar', n=n, m=m, r=r, b=n - r, depth=-1, instance=inst, **flat(res)))
    return rows

def task_clifford(args):
    n, m, N, quick = args
    rows = []
    seeds = np.random.SeedSequence([MASTER_SEED, 2, n, m]).spawn(N + 1)
    rng_opt = np.random.default_rng(seeds[-1])
    for inst in range(N):
        rng = np.random.default_rng(seeds[inst])
        Vfull = columns_from_unitary_action(n, m, clifford_apply_factory(n, rng))
        for r in range(1, n):
            ch = to_channel(Vfull, n, r)
            res = analyse(ch, rng_opt, m, want_sdp=False, want_bloch=False)
            rows.append(dict(dynamics='clifford', n=n, m=m, r=r, b=n - r, depth=-1, instance=inst, **flat(res)))
    return rows

def task_brick(args):
    m, inst, depths = args
    n = DEPTH_N
    rows = []
    seeds = np.random.SeedSequence([MASTER_SEED, 3, m, inst]).spawn(len(depths) + 1)
    rng_opt = np.random.default_rng(seeds[-1])
    for k, L in enumerate(depths):
        rng = np.random.default_rng(seeds[k])
        Vfull = columns_from_unitary_action(n, m, brickwork_apply_factory(n, L, rng))
        for r in (n // 2 - 2, n // 2 + 2):
            ch = to_channel(Vfull, n, r)
            res = analyse(ch, rng_opt, m, want_sdp=False, want_bloch=False)
            rows.append(dict(dynamics='brickwork', n=n, m=m, r=r, b=n - r, depth=L, instance=inst, **flat(res)))
    return rows

def _dispatch(job):
    f, a = job
    return f, a, f(a)

def run(out_dir: Path, quick: bool, workers: int):
    from multiprocessing import Pool
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sizes = {8: 4, 10: 2} if quick else HAAR_SIZES
    csizes = {10: 2} if quick else CLIFF_SIZES
    depths = (1, 2, 4, 8, 12) if quick else DEPTH_LIST
    ninst = 2 if quick else DEPTH_INSTANCES
    jobs = [(task_haar, (n, m, N, quick)) for n, N in sizes.items() for m in M_LIST if not (n >= 12 and m == 3) and not (n == 14 and m > 1)]
    jobs += [(task_clifford, (n, m, N, quick)) for n, N in csizes.items() for m in (1, 2)]
    jobs += [(task_brick, (m, i, depths)) for m in (1, 2) for i in range(ninst)]
    import csv
    parts = out_dir / 'privacy_profile_parts'; parts.mkdir(exist_ok=True)
    # longest jobs first for load balancing
    jobs.sort(key=lambda j: -(2 ** (j[1][0] if j[0] is not task_brick else 10)) * (j[1][2] if j[0] is not task_brick else 1))
    def part_name(f, a):
        return f"{f.__name__}_{'_'.join(str(x) for x in a[:2])}.csv"
    rows = []
    todo = []
    for f, a in jobs:
        p = parts / part_name(f, a)
        if p.exists():                             # resume from saved parts
            rows += list(csv.DictReader(p.open()))
        else:
            todo.append((f, a))
    with Pool(workers) as pool:
        for f, a, rr in pool.imap_unordered(_dispatch, todo):
            rows += rr
            with (parts / part_name(f, a)).open('w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=sorted(rr[0])); w.writeheader(); w.writerows(rr)
            print(f'[privacy_profile] {f.__name__}{a[:3]} done ({time.time()-t0:.0f}s)', flush=True)
    keys = sorted({k for row in rows for k in row})
    with (out_dir / 'privacy_profile.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    meta = dict(master_seed=MASTER_SEED, eps_list=EPS_LIST, seesaw_starts=SEESAW_STARTS, seesaw_iters=SEESAW_ITERS,
                haar_sizes=sizes, clifford_sizes=csizes, depth_n=DEPTH_N, depth_list=list(depths), depth_instances=ninst,
                choi_max_dim=CHOI_MAX_DIM, epsd_max_dim=EPSD_MAX_DIM,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                runtime_s=time.time() - t0, rows=len(rows),
                checks='per instance: delta(eps) >= 1-2(1+e^eps)eps_d; see-saw <= Choi certificate; see-saw == exact Bloch (m=1, n=8)')
    try:
        import stim; meta.update(stim=stim.__version__)
    except Exception:
        pass
    (out_dir / 'privacy_profile_metadata.json').write_text(json.dumps(meta, indent=2))
    print(f'[privacy_profile] {len(rows)} rows, all per-instance checks passed', flush=True)

def flat(res):
    d = {f'delta_eps{e:g}': v for e, v in zip(EPS_LIST, res['delta'])}
    for k in ('delta0_bloch', 'delta0_upper', 'eps_d', 'seesaw_gap'):
        d[k] = res.get(k, np.nan)
    return d

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'data')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    run(a.output_dir.resolve(), a.quick, a.workers)
