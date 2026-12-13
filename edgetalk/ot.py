"""Connected-component sparse joint competitive OT, accessible-band null, and BTES."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components

_MIN_POSITIVE = 1e-300


def _safe_exp(x: np.ndarray) -> np.ndarray:
    return np.exp(np.clip(x, -700.0, 700.0))


def _relative_change(cur: np.ndarray, prev: np.ndarray) -> float:
    denom = max(float(np.max(np.abs(cur))), float(np.max(np.abs(prev))), 1.0)
    return float(np.max(np.abs(cur - prev))) / denom


def _bipartite_components(mask: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Decompose finite entries of (n_L x n_R) interaction mask into connected components."""
    n_l, n_r = mask.shape
    rows, cols = np.nonzero(np.isfinite(mask))
    if rows.size == 0:
        return []
    n_tot = n_l + n_r
    adj_r = np.concatenate([rows, cols + n_l])
    adj_c = np.concatenate([cols + n_l, rows])
    adj = csr_matrix((np.ones(adj_r.size, dtype=np.int8), (adj_r, adj_c)), shape=(n_tot, n_tot))
    n_comp, labels = connected_components(adj, directed=False, return_labels=True)
    comps: List[Tuple[np.ndarray, np.ndarray]] = []
    for cid in range(n_comp):
        nodes = np.flatnonzero(labels == cid)
        l_idx = nodes[nodes < n_l]
        r_idx = nodes[nodes >= n_l] - n_l
        if l_idx.size and r_idx.size:
            comps.append((l_idx, r_idx))
    return comps


def _solve_ot_standard(
    a: np.ndarray,
    b: np.ndarray,
    C: coo_matrix,
    *,
    eps_p: float,
    penalty_coef: float,
    max_iter: int,
    tol: float,
) -> coo_matrix:
    """Solve sparse L1-penalized unbalanced entropic OT on positive-mass support."""
    C = C.tocoo(copy=False)
    K = C.copy()
    log_a = np.log(np.maximum(np.asarray(a, dtype=np.float64), _MIN_POSITIVE))
    log_b = np.log(np.maximum(np.asarray(b, dtype=np.float64), _MIN_POSITIVE))
    f = np.zeros(log_a.shape, dtype=np.float64)
    g = np.zeros(log_b.shape, dtype=np.float64)
    niter = 0
    err = np.inf
    while niter <= max_iter and err > tol:
        fprev = f.copy()
        gprev = g.copy()

        K.data = _safe_exp((-C.data + f[C.row] + g[C.col]) / eps_p)
        row_sum = np.asarray(K.sum(axis=1)).ravel()
        f = eps_p * log_a - eps_p * np.log(
            row_sum + _safe_exp((-penalty_coef + f) / eps_p) + _MIN_POSITIVE
        ) + f

        K.data = _safe_exp((-C.data + f[C.row] + g[C.col]) / eps_p)
        col_sum = np.asarray(K.sum(axis=0)).ravel()
        g = eps_p * log_b - eps_p * np.log(
            col_sum + _safe_exp((-penalty_coef + g) / eps_p) + _MIN_POSITIVE
        ) + g

        if niter % 10 == 0:
            err = 0.5 * (_relative_change(f, fprev) + _relative_change(g, gprev))
        niter += 1

    K.data = _safe_exp((-C.data + f[C.row] + g[C.col]) / eps_p)
    return K


def _solve_component_ot(
    L: np.ndarray,
    R: np.ndarray,
    A: np.ndarray,
    M_sp: csr_matrix,
    *,
    eps_p: float,
    penalty_coef: float,
    max_iter: int,
    tol: float,
) -> Dict[Tuple[int, int], csr_matrix]:
    """Solve collective sparse joint competitive OT on one bipartite component."""
    ns, n_l = L.shape
    nr, n_r = R.shape
    if ns == 0 or nr == 0 or M_sp.nnz == 0:
        return {}

    M_csr = M_sp.tocsr()
    l_nz = [np.flatnonzero(L[:, i] > 0) for i in range(n_l)]
    r_nz = [np.flatnonzero(R[:, j] > 0) for j in range(n_r)]

    c_data, c_row, c_col, valid_pairs = [], [], [], []
    for i in range(n_l):
        for j in range(n_r):
            if not np.isfinite(A[i, j]):
                continue
            si, rj = l_nz[i], r_nz[j]
            if si.size == 0 or rj.size == 0:
                continue
            sub = M_csr[si, :][:, rj].tocoo()
            if sub.nnz == 0:
                continue
            ok = np.isfinite(sub.data)
            if not np.any(ok):
                continue
            c_data.append(sub.data[ok].astype(np.float64, copy=False))
            c_row.append((si[sub.row[ok]] + i * ns).astype(np.int64, copy=False))
            c_col.append((rj[sub.col[ok]] + j * nr).astype(np.int64, copy=False))
            valid_pairs.append((i, j))

    if not c_data:
        return {}

    a = np.asarray(L, dtype=np.float64).T.ravel()
    b = np.asarray(R, dtype=np.float64).T.ravel()
    C_full = coo_matrix(
        (np.concatenate(c_data), (np.concatenate(c_row), np.concatenate(c_col))),
        shape=(n_l * ns, n_r * nr),
    ).tocsr()

    nz_a = np.flatnonzero(a > 0).astype(np.int64)
    nz_b = np.flatnonzero(b > 0).astype(np.int64)
    if nz_a.size == 0 or nz_b.size == 0:
        return {}

    C_nz = C_full[nz_a][:, nz_b]
    if C_nz.nnz == 0:
        return {}

    P_nz = _solve_ot_standard(
        a[nz_a],
        b[nz_b],
        C_nz.tocoo(),
        eps_p=eps_p,
        penalty_coef=penalty_coef,
        max_iter=max_iter,
        tol=tol,
    ).tocoo()
    P_full = coo_matrix(
        (P_nz.data, (nz_a[P_nz.row], nz_b[P_nz.col])),
        shape=(n_l * ns, n_r * nr),
    ).tocsr()

    return {
        (i, j): P_full[i * ns : (i + 1) * ns, j * nr : (j + 1) * nr].tocsr()
        for i, j in valid_pairs
    }


def _solve_component_null_mass_only(
    l_mass: np.ndarray,
    r_mass: np.ndarray,
    accessible_sender: np.ndarray,
    accessible_receiver: np.ndarray,
    A_sub: np.ndarray,
    M_sp: csr_matrix,
    *,
    eps_p: float,
    penalty_coef: float,
    max_iter: int,
    tol: float,
) -> Dict[Tuple[int, int], float]:
    """Solve accessible-band uniform null OT and return total null transport mass per pair."""
    n_acc_s = int(np.count_nonzero(accessible_sender))
    n_acc_r = int(np.count_nonzero(accessible_receiver))
    if n_acc_s == 0 or n_acc_r == 0 or M_sp.nnz == 0:
        return {}

    M_sub = M_sp.tocsr()[accessible_sender][:, accessible_receiver].tocsr()
    if M_sub.nnz == 0:
        return {}

    lr_mask = np.isfinite(A_sub)
    lm = np.asarray(l_mass, dtype=np.float64)
    rm = np.asarray(r_mass, dtype=np.float64)
    active_l = np.flatnonzero((lm > 0) & lr_mask[:, rm > 0].any(axis=1))
    active_r = np.flatnonzero((rm > 0) & lr_mask[lm > 0, :].any(axis=0))
    if active_l.size == 0 or active_r.size == 0:
        return {}

    B = np.isfinite(A_sub[np.ix_(active_l, active_r)]).astype(np.float64)
    if not np.any(B):
        return {}

    K_sp = M_sub.copy()
    K_sp.data = _safe_exp(-K_sp.data / eps_p)

    log_a = np.log(np.maximum(lm[active_l] / float(n_acc_s), _MIN_POSITIVE))[None, :]
    log_b = np.log(np.maximum(rm[active_r] / float(n_acc_r), _MIN_POSITIVE))[None, :]
    f = np.zeros((n_acc_s, active_l.size), dtype=np.float64)
    g = np.zeros((n_acc_r, active_r.size), dtype=np.float64)
    err = np.inf
    niter = 0
    while niter <= max_iter and err > tol:
        fprev = f.copy()
        gprev = g.copy()

        U = _safe_exp(f / eps_p)
        V = _safe_exp(g / eps_p)
        row_sum = U * ((K_sp @ V) @ B.T)
        f = eps_p * log_a - eps_p * np.log(
            row_sum + _safe_exp((-penalty_coef + f) / eps_p) + _MIN_POSITIVE
        ) + f

        U = _safe_exp(f / eps_p)
        col_sum = V * ((K_sp.T @ U) @ B)
        g = eps_p * log_b - eps_p * np.log(
            col_sum + _safe_exp((-penalty_coef + g) / eps_p) + _MIN_POSITIVE
        ) + g

        if niter % 10 == 0:
            err = 0.5 * (_relative_change(f, fprev) + _relative_change(g, gprev))
        niter += 1

    U = _safe_exp(f / eps_p)
    V = _safe_exp(g / eps_p)
    mass_mat = np.asarray(U.T @ (K_sp @ V)) * B
    out: Dict[Tuple[int, int], float] = {}
    rr, cc = np.where(B > 0)
    for li, rj in zip(rr, cc):
        m = float(mass_mat[li, rj])
        if m > 0.0 and np.isfinite(m):
            out[(int(active_l[li]), int(active_r[rj]))] = m
    return out


def solve_joint_ot(
    sender_matrix: np.ndarray,
    receiver_matrix: np.ndarray,
    interaction_mask: np.ndarray,
    spatial_cost: csr_matrix,
    *,
    eps_p: float = 0.1,
    penalty_coef: float = 0.1,
    max_iter: int = 10000,
    tol: float = 1e-5,
    max_workers: int = 1,
) -> Tuple[Dict[Tuple[int, int], csr_matrix], Dict[Tuple[int, int], float]]:
    """Run observed joint competitive OT and accessible-band uniform null OT across components."""
    if spatial_cost.nnz == 0:
        return {}, {}

    comps = _bipartite_components(interaction_mask)
    if not comps:
        return {}, {}

    acc_s = np.asarray(spatial_cost.getnnz(axis=1) > 0, dtype=bool)
    acc_r = np.asarray(spatial_cost.getnnz(axis=0) > 0, dtype=bool)
    if not np.any(acc_s) or not np.any(acc_r):
        return {}, {}

    s_mass_all = np.asarray(sender_matrix[acc_s, :].sum(axis=0), dtype=np.float64).ravel()
    r_mass_all = np.asarray(receiver_matrix[acc_r, :].sum(axis=0), dtype=np.float64).ravel()

    def _run_one(comp: Tuple[np.ndarray, np.ndarray]):
        l_idx, r_idx = comp
        A_sub = interaction_mask[np.ix_(l_idx, r_idx)]
        obs_sub = _solve_component_ot(
            sender_matrix[:, l_idx],
            receiver_matrix[:, r_idx],
            A_sub,
            spatial_cost,
            eps_p=eps_p,
            penalty_coef=penalty_coef,
            max_iter=max_iter,
            tol=tol,
        )
        null_sub = _solve_component_null_mass_only(
            s_mass_all[l_idx],
            r_mass_all[r_idx],
            acc_s,
            acc_r,
            A_sub,
            spatial_cost,
            eps_p=eps_p,
            penalty_coef=penalty_coef,
            max_iter=max_iter,
            tol=tol,
        )
        obs_mapped = {(int(l_idx[i]), int(r_idx[j])): mat for (i, j), mat in obs_sub.items()}
        null_mapped = {(int(l_idx[i]), int(r_idx[j])): val for (i, j), val in null_sub.items()}
        return obs_mapped, null_mapped

    observed: Dict[Tuple[int, int], csr_matrix] = {}
    null_masses: Dict[Tuple[int, int], float] = {}

    if int(max_workers) <= 1 or len(comps) <= 1:
        for comp in comps:
            o_m, n_m = _run_one(comp)
            observed.update(o_m)
            null_masses.update(n_m)
    else:
        with ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
            for o_m, n_m in pool.map(_run_one, comps):
                observed.update(o_m)
                null_masses.update(n_m)

    return observed, null_masses


def compute_btes(observed_mass: float, null_mass: float) -> float:
    """Compute Boundary Transport Enrichment Score log2(observed / null)."""
    if observed_mass > 0.0 and null_mass > 0.0:
        return float(np.log2(observed_mass / null_mass))
    return float("nan")


__all__ = [
    "solve_joint_ot",
    "compute_btes",
]
