"""Stretch goal: is there a smarter way to find the revenue-maximizing markup
than evaluating all 18 grid points?

Compares three strategies on the real artifact:

  grid18   what the service ships. One batched predict_proba of (k * 18) rows,
           where k = distinct star ratings. This is the behavioural contract.
  scipy    `minimize_scalar(method="bounded")`, the thing the problem statement points at.
           Sequential in markup AND scalar in star group, because its signature
           takes a scalar objective. This is what reaching for the library costs.
  newton   exploits the fact that the model is a logistic regression, so the
           logit is affine in markup. Solves the first-order condition directly
           with no model calls at all.

`scipy` scores roughly as many model rows as the shipped grid and takes ~3,000x
longer to do it. What costs time here is the call boundary, not the arithmetic.

Run from the project root:
    .venv/bin/python optimizer_compare.py | tee runs/optimizer_compare.txt
"""
import time

import numpy as np
from scipy.optimize import minimize_scalar

import pricing_service as ps  # installs the scaler feature-name warning filter on import


def p_book(uniq_stars, ctx, markups):
    return ps.MODEL.predict_proba(
        ps.SCALER.transform(ps.feature_matrix(uniq_stars, ctx, markups)))[:, 1]


# --- strategy 1: the shipped grid ------------------------------------------

def grid18(uniq, ctx):
    """Returns (best_markup_per_group, model_rows_evaluated, model_calls)."""
    k = len(uniq)
    p = p_book(np.repeat(uniq, ps.MARKUP_STEPS), ctx, np.tile(ps.GRID, k))
    rev = p.reshape(k, ps.MARKUP_STEPS) * ps.GRID    # per unit of base fare
    return ps.GRID[rev.argmax(axis=1)], k * ps.MARKUP_STEPS, 1


# --- strategy 2: black-box search, the way the problem statement suggests reaching for it ----

def scipy_bounded(uniq, ctx):
    """`scipy.optimize.minimize_scalar`, bounded Brent on the continuous interval.

    Its interface is scalar, and that is the whole finding: one solve per star group,
    each a chain of SEQUENTIAL single-row model calls. There is no batched entry point
    to hand it, so it gives up exactly the property that made the grid cheap.
    """
    out, calls = [], 0
    for s in uniq:
        r = minimize_scalar(lambda m: -p_book(s, ctx, m)[0] * m,
                            bounds=(ps.MARKUP_MIN, ps.MARKUP_MAX), method="bounded")
        out.append(r.x)
        calls += r.nfev
    return np.array(out), calls, calls


# --- strategy 3: closed-form first-order condition --------------------------

def affine_logit(uniq, ctx):
    """logit(m) = A + B*m. Exact for a logistic regression behind a StandardScaler."""
    coef, mean, scale = ps.MODEL.coef_[0], ps.SCALER.mean_, ps.SCALER.scale_
    im = ps.COL["markup_shown"]
    B = coef[im] / scale[im]
    base = float(ps.MODEL.intercept_[0]) - coef[im] * mean[im] / scale[im]
    for name, value in (("lead_time_days", ctx.lead_time_days),
                        ("is_mobile", float(ctx.device_type == "mobile")),
                        ("is_returning", float(ctx.user_segment == "returning_user"))):
        j = ps.COL[name]
        base += coef[j] * (value - mean[j]) / scale[j]
    j = ps.COL["star_rating"]
    A = base + coef[j] * (uniq - mean[j]) / scale[j]
    return A, B


NEWTON_ITERS = 6  # quadratic convergence; 6 steps reach machine precision from the midpoint


def newton(uniq, ctx):
    """d/dm [m * sigmoid(A+Bm)] = 0  <=>  g(m) = 1 + B*m*(1-sigmoid(A+Bm)) = 0.

    Newton-Raphson on g, which converges quadratically, so this is the fair version
    of "smarter than grid": no model calls at all, the coefficients are read straight
    off the artifact.
    """
    A, B = affine_logit(uniq, ctx)

    def g_and_slope(m):
        s = 1.0 / (1.0 + np.exp(-(A + B * m)))
        g = 1.0 + B * m * (1.0 - s)
        dg = B * (1.0 - s) * (1.0 - B * m * s)
        return g, dg

    m = np.full(len(uniq), 0.5 * (ps.MARKUP_MIN + ps.MARKUP_MAX))
    for _ in range(NEWTON_ITERS):
        g, dg = g_and_slope(m)
        m = np.clip(m - g / np.where(dg == 0, 1e-12, dg), ps.MARKUP_MIN, ps.MARKUP_MAX)

    # revenue may still be rising at the cap, in which case the root is outside
    interior = g_and_slope(np.full(len(uniq), ps.MARKUP_MAX))[0] < 0
    return np.where(interior, m, ps.MARKUP_MAX), 0, 0


# --- comparison -------------------------------------------------------------

def revenue_at(uniq, ctx, markups):
    """Expected revenue per unit of base fare, scored by the real model."""
    return p_book(uniq, ctx, markups) * markups


def snap(markups):
    return ps.GRID[np.abs(markups[:, None] - ps.GRID).argmin(axis=1)]


def timed(fn, uniq, ctx, repeats=20):
    fn(uniq, ctx)
    t0 = time.perf_counter()
    for _ in range(repeats):
        out = fn(uniq, ctx)
    return out, (time.perf_counter() - t0) / repeats * 1000


def main():
    rng = np.random.default_rng(0)
    contexts = [ps.Context(device_type=d, user_segment=u, lead_time_days=float(l))
                for d in ("mobile", "desktop") for u in ("returning_user", "new_user")
                for l in (0, 1, 5, 30, 365)]

    shapes = {
        "typical search (4 distinct star ratings)": np.array([2.0, 3.0, 4.0, 5.0]),
        "worst accepted case (250 distinct stars)": np.round(rng.uniform(1, 5, 250), 3),
    }

    # sanity: the affine logit must reproduce the model, or `newton` is solving the wrong problem
    uniq = shapes["typical search (4 distinct star ratings)"]
    A, B = affine_logit(uniq, contexts[0])
    m = np.full(len(uniq), 0.17)
    assert np.allclose(1 / (1 + np.exp(-(A + B * m))), p_book(uniq, contexts[0], m)), \
        "affine logit does not match predict_proba"
    print("affine-logit identity verified against predict_proba\n")

    for shape, uniq in shapes.items():
        print(f"## {shape}  (k={len(uniq)})")
        rows = []
        for name, fn in (("grid18", grid18), ("scipy", scipy_bounded), ("newton", newton)):
            (markups, n_rows, n_calls), ms = timed(fn, uniq, contexts[0])
            rows.append((name, markups, n_rows, n_calls, ms))

        base_markups = rows[0][1]
        base_rev = revenue_at(uniq, contexts[0], base_markups)
        print(f"{'strategy':8s} {'model rows':>11s} {'calls':>6s} {'ms/req':>8s} "
              f"{'revenue vs grid':>16s} {'snaps to grid':>14s}")
        for name, markups, n_rows, n_calls, ms in rows:
            rev = revenue_at(uniq, contexts[0], markups)
            delta = (rev.sum() - base_rev.sum()) / base_rev.sum() * 100
            agree = (snap(markups) == base_markups).mean() * 100
            print(f"{name:8s} {n_rows:11d} {n_calls:6d} {ms:8.3f} {delta:+15.4f}% "
                  f"{agree:13.1f}%")
        print()

    # Where does the optimum actually sit for the shipped artifact?
    uniq = shapes["worst accepted case (250 distinct stars)"]
    at_cap = sum(int((grid18(uniq, c)[0] == ps.MARKUP_MAX).sum()) for c in contexts)
    print(f"## shipped artifact: {at_cap}/{len(contexts) * len(uniq)} optima land on the "
          f"{ps.MARKUP_MAX} cap")
    print("   With this model, revenue is still rising at the top of the allowed range, so the")
    print("   grid returns the boundary. Nothing in the service assumes that; the test suite")
    print("   pins interior optima by retraining the coefficient, exactly as below.\n")

    # An interior optimum is the only regime where accuracy is a real trade-off.
    import copy
    hot = copy.deepcopy(ps.MODEL)
    hot.coef_[0][ps.COL["markup_shown"]] *= 3
    real_model, ps.MODEL = ps.MODEL, hot
    try:
        uniq = shapes["typical search (4 distinct star ratings)"]
        (g_m, _, _), g_ms = timed(grid18, uniq, contexts[0])
        (n_m, _, _), n_ms = timed(newton, uniq, contexts[0])
        g_rev, n_rev = revenue_at(uniq, contexts[0], g_m), revenue_at(uniq, contexts[0], n_m)
        print("## interior optimum (markup coefficient x3, as in the regression test)")
        print(f"   grid18 markups : {np.round(g_m, 4).tolist()}  ({g_ms:.3f} ms)")
        print(f"   newton markups : {np.round(n_m, 4).tolist()}  ({n_ms:.3f} ms)")
        print(f"   continuous optimum earns {(n_rev.sum() - g_rev.sum()) / g_rev.sum() * 100:+.4f}% "
              f"more expected revenue than the 18-point grid")
        print("   That gap is the grid's discretisation cost, and it is the only thing a solver")
        print("   would buy. It also changes customer-visible prices, so it is a product")
        print("   decision, not a performance one.\n")
    finally:
        ps.MODEL = real_model


if __name__ == "__main__":
    main()
