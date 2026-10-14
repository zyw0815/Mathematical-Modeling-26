from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

import config as C

T = C.T
NX, NC, ND, NE = 0, T, 2 * T, 3 * T
NS = 4 * T
NVAR = 5 * T + 1


def soc_bounds(s_init, margin):
    j = np.arange(T + 1)
    lb = np.minimum(C.E_LO + margin, s_init + j * C.ETA_C * C.E_STEP_MAX)
    ub = np.maximum(C.E_HI - margin, s_init - j * C.E_STEP_MAX / C.ETA_D)
    lb = np.clip(lb, C.E_LO, C.E_HI)
    ub = np.clip(ub, C.E_LO, C.E_HI)
    return lb, np.maximum(ub, lb)


def solve_day(price, load, pv, *, s_init=None, terminal="free", lam=0.0,
              allow_emergency=True, emergency_mult=None, s_terminal=None,
              soc_margin=0.0):
    kap = C.K_EMERGENCY if emergency_mult is None else emergency_mult
    obj = np.zeros(NVAR)
    obj[NX:NX + T] = price
    obj[NE:NE + T] = kap * price
    if lam:
        obj[NS + T] -= lam

    r = np.arange(T)
    A_ub = sparse.csr_matrix(
        (np.concatenate([-np.ones(T), -np.ones(T), -np.ones(T), np.ones(T)]),
         (np.concatenate([r, r, r, r]),
          np.concatenate([NX + r, ND + r, NE + r, NC + r]))), shape=(T, NVAR))
    b_ub = pv - load

    A_eq = sparse.csr_matrix(
        (np.concatenate([np.ones(T), -np.ones(T),
                         np.full(T, -C.ETA_C), np.full(T, 1.0 / C.ETA_D)]),
         (np.concatenate([r, r, r, r]),
          np.concatenate([NS + 1 + r, NS + r, NC + r, ND + r]))), shape=(T, NVAR))
    b_eq = np.zeros(T)

    extra, eb = [], []
    if s_init is not None:
        row = np.zeros(NVAR); row[NS] = 1.0
        extra.append(row); eb.append(float(s_init))
    if terminal == "cyclic":
        row = np.zeros(NVAR); row[NS] = 1.0; row[NS + T] = -1.0
        extra.append(row); eb.append(0.0)
    elif terminal == "fixed":
        row = np.zeros(NVAR); row[NS + T] = 1.0
        extra.append(row); eb.append(float(s_terminal))
    if extra:
        A_eq = sparse.vstack([A_eq, sparse.csr_matrix(np.array(extra))], format="csr")
        b_eq = np.concatenate([b_eq, np.array(eb)])

    lb = np.zeros(NVAR); ub = np.full(NVAR, np.inf)
    ub[NC:NC + T] = C.E_STEP_MAX
    ub[ND:ND + T] = C.E_STEP_MAX
    if not allow_emergency:
        ub[NE:NE + T] = 0.0
    slb, sub = soc_bounds(s_init if s_init is not None else C.E_INIT, soc_margin)
    lb[NS:NS + T + 1], ub[NS:NS + T + 1] = slb, sub
    if s_init is None:
        lb[NS], ub[NS] = C.E_LO, C.E_HI

    res = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=np.column_stack([lb, ub]), method="highs")
    if not res.success:
        raise RuntimeError(f"LP 失败: {res.message}")
    z = res.x
    out = dict(x=z[NX:NX + T], c=z[NC:NC + T], d=z[ND:ND + T],
               e=z[NE:NE + T], S=z[NS:NS + T + 1], res=res)
    out["cost"] = float(price @ out["x"] + kap * (price @ out["e"]))
    return out


def solve_two_stage(price, load_sc, pv_sc, *, s_init, prob=None,
                    terminal="free", lam=0.0, s_terminal=None,
                    emergency_mult=None, soc_margin=0.0):
    N = load_sc.shape[0]
    if prob is None:
        prob = np.full(N, 1.0 / N)
    kap = C.K_EMERGENCY if emergency_mult is None else emergency_mult

    per = 3 * T + (T + 1)
    nvar = T + N * per
    cc, cd, ce, cs = 0, T, 2 * T, 3 * T

    obj = np.zeros(nvar); obj[:T] = price
    ru, cu, vu, bu = [], [], [], []
    re, ck, ve, be = [], [], [], []
    lb = np.zeros(nvar); ub = np.full(nvar, np.inf)
    slb, sub = soc_bounds(s_init, soc_margin)
    r0u = r0e = 0
    ar = np.arange(T)

    for n in range(N):
        base = T + n * per
        w = prob[n]
        obj[base + ce: base + ce + T] = w * kap * price

        rr = r0u + ar
        ru += [rr, rr, rr, rr]
        cu += [ar, base + cd + ar, base + ce + ar, base + cc + ar]
        vu += [-np.ones(T), -np.ones(T), -np.ones(T), np.ones(T)]
        bu.append(pv_sc[n] - load_sc[n]); r0u += T

        rr = r0e + ar
        re += [rr, rr, rr, rr]
        ck += [base + cs + 1 + ar, base + cs + ar, base + cc + ar, base + cd + ar]
        ve += [np.ones(T), -np.ones(T), np.full(T, -C.ETA_C), np.full(T, 1.0 / C.ETA_D)]
        be.append(np.zeros(T)); r0e += T

        re.append(np.array([r0e])); ck.append(np.array([base + cs]))
        ve.append(np.array([1.0])); be.append(np.array([s_init])); r0e += 1

        if terminal == "cyclic":
            re.append(np.array([r0e, r0e]))
            ck.append(np.array([base + cs + T, base + cs]))
            ve.append(np.array([1.0, -1.0])); be.append(np.array([0.0])); r0e += 1
        elif terminal == "fixed":
            re.append(np.array([r0e])); ck.append(np.array([base + cs + T]))
            ve.append(np.array([1.0])); be.append(np.array([s_terminal])); r0e += 1
        elif lam:
            obj[base + cs + T] -= w * lam

        ub[base + cc: base + cc + T] = C.E_STEP_MAX
        ub[base + cd: base + cd + T] = C.E_STEP_MAX
        lb[base + cs: base + cs + T + 1] = slb
        ub[base + cs: base + cs + T + 1] = sub

    A_ub = sparse.csr_matrix((np.concatenate(vu),
                              (np.concatenate(ru), np.concatenate(cu))), shape=(r0u, nvar))
    A_eq = sparse.csr_matrix((np.concatenate(ve),
                              (np.concatenate(re), np.concatenate(ck))), shape=(r0e, nvar))
    res = linprog(obj, A_ub=A_ub, b_ub=np.concatenate(bu),
                  A_eq=A_eq, b_eq=np.concatenate(be),
                  bounds=np.column_stack([lb, ub]), method="highs")
    if not res.success:
        raise RuntimeError(f"两阶段 LP 失败: {res.message}")

    z = res.x
    out = {"x": z[:T], "obj": float(res.fun), "scen": []}
    for n in range(N):
        base = T + n * per
        out["scen"].append(dict(c=z[base + cc: base + cc + T],
                                d=z[base + cd: base + cd + T],
                                e=z[base + ce: base + ce + T],
                                S=z[base + cs: base + cs + T + 1]))
    return out


def simulate_causal(x, load_act, pv_act, s_init):
    c = np.zeros(T); d = np.zeros(T); e = np.zeros(T)
    S = np.zeros(T + 1); S[0] = s_init
    for t in range(T):
        r = load_act[t] - pv_act[t] - x[t]
        s = S[t]
        if r > 1e-12:
            dt = min(r, C.E_STEP_MAX, max(0.0, s - C.E_LO) * C.ETA_D)
            d[t] = dt; e[t] = max(0.0, r - dt)
            s -= dt / C.ETA_D
        elif r < -1e-12:
            ct = min(-r, C.E_STEP_MAX, max(0.0, C.E_HI - s) / C.ETA_C)
            c[t] = ct
            s += ct * C.ETA_C
        S[t + 1] = s
    return dict(c=c, d=d, e=e, S=S)


def clairvoyant_recourse(price, x, load_act, pv_act, s_init, lam=0.0):
    net = load_act - pv_act - x
    m = T
    nv = 3 * m + (m + 1)
    ic, idd, ie, is_ = 0, m, 2 * m, 3 * m
    obj = np.zeros(nv); obj[ie:ie + m] = C.K_EMERGENCY * price; obj[is_ + m] = -lam
    r = np.arange(m)
    A_ub = sparse.csr_matrix((np.concatenate([np.ones(m), -np.ones(m), -np.ones(m)]),
                              (np.concatenate([r, r, r]),
                               np.concatenate([ic + r, idd + r, ie + r]))), shape=(m, nv))
    A_eq = sparse.csr_matrix((np.concatenate([np.ones(m), -np.ones(m),
                                              np.full(m, -C.ETA_C), np.full(m, 1 / C.ETA_D)]),
                              (np.concatenate([r, r, r, r]),
                               np.concatenate([is_ + 1 + r, is_ + r, ic + r, idd + r]))),
                             shape=(m, nv))
    row = np.zeros(nv); row[is_] = 1.0
    A_eq = sparse.vstack([A_eq, sparse.csr_matrix(row)], format="csr")
    lb = np.zeros(nv); ub = np.full(nv, np.inf)
    ub[ic:ic + m] = C.E_STEP_MAX; ub[idd:idd + m] = C.E_STEP_MAX
    lb[is_:is_ + m + 1] = C.E_LO; ub[is_:is_ + m + 1] = C.E_HI
    res = linprog(obj, A_ub=A_ub, b_ub=-net, A_eq=A_eq,
                  b_eq=np.concatenate([np.zeros(m), [s_init]]),
                  bounds=np.column_stack([lb, ub]), method="highs")
    if not res.success:
        return None
    z = res.x
    return dict(c=z[ic:ic + m], d=z[idd:idd + m], e=z[ie:ie + m],
                S=z[is_:is_ + m + 1])


def solve_clairvoyant(price, load, pv, *, e_lo=None, e_hi=None, e_step=None):
    shape = np.shape(price)
    p = np.asarray(price, float).ravel()
    L = np.asarray(load, float).ravel(); G = np.asarray(pv, float).ravel()
    n = p.size
    nv = 4 * n + 1
    ix, ic, idd, iS = 0, n, 2 * n, 3 * n
    r = np.arange(n)
    A_ub = sparse.csr_matrix((np.r_[-np.ones(n), -np.ones(n), np.ones(n)],
                              (np.r_[r, r, r], np.r_[ix + r, idd + r, ic + r])), shape=(n, nv))
    A_eq = sparse.csr_matrix((np.r_[np.ones(n), -np.ones(n), np.full(n, -C.ETA_C), np.full(n, 1 / C.ETA_D)],
                              (np.r_[r, r, r, r], np.r_[iS + 1 + r, iS + r, ic + r, idd + r])),
                             shape=(n, nv))
    lb = np.zeros(nv); ub = np.full(nv, np.inf)
    em = C.E_STEP_MAX if e_step is None else e_step
    ub[ic:ic + n] = em; ub[idd:idd + n] = em
    lb[iS:] = C.E_LO if e_lo is None else e_lo
    ub[iS:] = C.E_HI if e_hi is None else e_hi
    obj = np.zeros(nv); obj[ix:ix + n] = p
    res = linprog(obj, A_ub=A_ub, b_ub=G - L, A_eq=A_eq, b_eq=np.zeros(n),
                  bounds=np.c_[lb, ub], method="highs")
    if res.status != 0:
        raise RuntimeError(f"完全信息下界求解失败: {res.message}")
    z = res.x
    return dict(cost=float(res.fun), x=z[ix:ix + n].reshape(shape),
                c=z[ic:ic + n].reshape(shape), d=z[idd:idd + n].reshape(shape),
                S=z[iS:iS + n + 1])


def day_cost(price, x, e, *, emergency_mult=None):
    kap = C.K_EMERGENCY if emergency_mult is None else emergency_mult
    return float(price @ x + kap * (price @ e))


def adjust_cost(price, plan, adj, e):
    under = np.maximum(plan - adj, 0.0)
    over = np.maximum(adj - plan, 0.0)
    return float(price @ np.minimum(plan, adj)
                 + C.K_DEFAULT * (price @ under)
                 + C.K_EXCESS * (price @ over)
                 + C.K_EMERGENCY * (price @ e))


def solve_adjust(price, q, t0, s_init, load_sc, pv_sc, *, lam=0.0,
                 emergency_mult=None, soc_margin=0.0, a_fixed=None):
    kap = C.K_EMERGENCY if emergency_mult is None else emergency_mult
    m = T - t0
    N = load_sc.shape[0]
    prob = np.full(N, 1.0 / N)

    per = 3 * m + (m + 1)
    nvar = 2 * m + N * per
    iu, iw = 0, m
    cc, cd, ce, cs = 0, m, 2 * m, 3 * m

    obj = np.zeros(nvar)
    obj[iu:iu + m] = C.K_EXCESS * price[t0:]
    obj[iw:iw + m] = -C.K_DEFAULT * price[t0:]

    ru, cu, vu, bu = [], [], [], []
    re, ck, ve, be = [], [], [], []
    lb = np.zeros(nvar); ub = np.full(nvar, np.inf)
    ub[iw:iw + m] = q[t0:]
    slb, sub = soc_bounds(s_init, soc_margin)
    slb, sub = slb[:m + 1], sub[:m + 1]
    ar = np.arange(m)
    r0u = r0e = 0

    for n in range(N):
        base = 2 * m + n * per
        w_ = prob[n]
        obj[base + ce: base + ce + m] = w_ * kap * price[t0:]

        rr = r0u + ar
        ru += [rr, rr, rr, rr, rr]
        cu += [iu + ar, iw + ar, base + cd + ar, base + ce + ar, base + cc + ar]
        vu += [-np.ones(m), np.ones(m), -np.ones(m), -np.ones(m), np.ones(m)]
        bu.append(pv_sc[n] - load_sc[n] + q[t0:]); r0u += m

        rr = r0e + ar
        re += [rr, rr, rr, rr]
        ck += [base + cs + 1 + ar, base + cs + ar, base + cc + ar, base + cd + ar]
        ve += [np.ones(m), -np.ones(m), np.full(m, -C.ETA_C), np.full(m, 1.0 / C.ETA_D)]
        be.append(np.zeros(m)); r0e += m

        re.append(np.array([r0e])); ck.append(np.array([base + cs]))
        ve.append(np.array([1.0])); be.append(np.array([s_init])); r0e += 1
        if lam:
            obj[base + cs + m] -= w_ * lam

        ub[base + cc: base + cc + m] = C.E_STEP_MAX
        ub[base + cd: base + cd + m] = C.E_STEP_MAX
        lb[base + cs: base + cs + m + 1] = slb
        ub[base + cs: base + cs + m + 1] = sub

    A_ub = sparse.csr_matrix((np.concatenate(vu),
                              (np.concatenate(ru), np.concatenate(cu))), shape=(r0u, nvar))
    A_eq = sparse.csr_matrix((np.concatenate(ve),
                              (np.concatenate(re), np.concatenate(ck))), shape=(r0e, nvar))
    res = linprog(obj, A_ub=A_ub, b_ub=np.concatenate(bu),
                  A_eq=A_eq, b_eq=np.concatenate(be),
                  bounds=np.column_stack([lb, ub]), method="highs")
    if not res.success:
        return q[t0:].copy(), False
    z = res.x
    a = q[t0:] + z[iu:iu + m] - z[iw:iw + m]
    return np.maximum(a, 0.0), True
