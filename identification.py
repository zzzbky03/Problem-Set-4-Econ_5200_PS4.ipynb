"""Three identification strategies behind one interface (ECON 5200 PS4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
from rdrobust import rdrobust

# your estimator for selection on observables


def estimate_adjusted(df: pd.DataFrame, outcome: str, treatment: str,
                      covariates: list[str] | None = None) -> dict:
    """Selection on observables: OLS of the outcome on the treatment and the covariates.

    Returns a dict with estimate, se, ci_low, ci_high and n.
    """
    if covariates is None:
        covariates = []
    formula = outcome + " ~ " + " + ".join([treatment] + covariates)
    fit = smf.ols(formula, data=df).fit()
    ci = fit.conf_int().loc[treatment]
    result = {}
    result["estimate"] = float(fit.params[treatment])
    result["se"] = float(fit.bse[treatment])
    result["ci_low"] = float(ci[0])
    result["ci_high"] = float(ci[1])
    result["n"] = int(fit.nobs)
    return result

# your IV estimator (distance as the instrument)


def estimate_iv(df: pd.DataFrame, outcome: str, treatment: str,
                covariates: list[str] | None = None, instrument: str = "distance") -> dict:
    """2SLS with one instrument. The covariates go in both stages.

    Returns the same keys as estimate_adjusted, plus first_stage_F.
    """
    if covariates is None:
        covariates = []
    rhs = " + ".join(["1"] + covariates)
    formula = outcome + " ~ " + rhs + " + [" + treatment + " ~ " + instrument + "]"
    fit = IV2SLS.from_formula(formula, data=df).fit()
    first = smf.ols(treatment + " ~ " + " + ".join([instrument] + covariates), data=df).fit()
    ci = fit.conf_int().loc[treatment]
    result = {}
    result["estimate"] = float(fit.params[treatment])
    result["se"] = float(fit.std_errors[treatment])
    result["ci_low"] = float(ci["lower"])
    result["ci_high"] = float(ci["upper"])
    result["n"] = int(fit.nobs)
    result["first_stage_F"] = float(first.tvalues[instrument] ** 2)
    return result

# your fuzzy RD estimator (the eligibility cutoff)


def estimate_rd(df: pd.DataFrame, outcome: str, treatment: str,
                covariates: list[str] | None = None, running: str = "prior_earn",
                cutoff: float = 25.0, h: float | None = None,
                cluster: str | None = None) -> dict:
    """Fuzzy RD with local linear fits (rdrobust). Eligible is below the cutoff.

    The running variable is recentred as cutoff - running, so the eligible side is
    on the right. The estimate is the conventional one; se and CI are the robust row.
    Returns the same keys as estimate_adjusted, plus h.
    """
    x = cutoff - df[running]
    covs = None
    if covariates:
        covs = df[covariates]
    clus = None
    if cluster is not None:
        clus = df[cluster]
    fit = rdrobust(y=df[outcome], x=x, c=0, fuzzy=df[treatment], h=h, covs=covs, cluster=clus)
    result = {}
    result["estimate"] = float(fit.coef.loc["Conventional", "Coeff"])
    result["se"] = float(fit.se.loc["Robust", "Std. Err."])
    result["ci_low"] = float(fit.ci.loc["Robust", "CI Lower"])
    result["ci_high"] = float(fit.ci.loc["Robust", "CI Upper"])
    result["n"] = int(fit.N_h[0] + fit.N_h[1])
    result["h"] = float(fit.bws.loc["h", "left"])
    return result


def recovers(result: dict, truth: float, k: float = 4) -> bool:
    """True when the estimate is within k standard errors of the truth."""
    return abs(result["estimate"] - truth) <= k * result["se"]


def world_adjusted(seed: int, n: int = 20000) -> tuple[pd.DataFrame, float]:
    """A world where enrolment depends only on observed covariates. Truth: the average effect."""
    r = np.random.default_rng(seed)
    educ = 12 + r.normal(0, 2.2, n)
    prior = r.normal(30, 8, n)
    effect = 2.5 - 0.05 * (prior - 30) + 0.4 * r.normal(0, 1, n)
    enrol = (-0.5 + 0.2 * (educ - 12) - 0.06 * (prior - 30) + r.normal(0, 1, n) > 0).astype(int)
    earnings = 10 + 0.7 * prior + 0.3 * educ + effect * enrol + r.normal(0, 4, n)
    df = pd.DataFrame({"educ": educ, "prior_earn": prior, "enrol": enrol, "earnings": earnings})
    return df, float(effect.mean())


def world_iv(seed: int, n: int = 20000) -> tuple[pd.DataFrame, float]:
    """A world with hidden motivation and a valid distance instrument. Truth: the complier effect."""
    r = np.random.default_rng(seed)
    mot = r.normal(0, 1, n)
    educ = 12 + mot + r.normal(0, 2, n)
    prior = r.normal(30, 8, n)
    distance = r.uniform(1, 40, n)
    effect = 2.5 - 0.05 * (prior - 30) + 0.4 * mot
    pull = -0.6 + 0.8 * mot - 0.06 * (prior - 30) + r.normal(0, 1, n)
    enrol = (pull - 0.04 * distance > 0).astype(int)
    earnings = 10 + 0.7 * prior + 2.0 * mot + effect * enrol + r.normal(0, 4, n)
    df = pd.DataFrame({"educ": educ, "prior_earn": prior, "distance": distance,
                       "enrol": enrol, "earnings": earnings})
    df["effect_x_enrol"] = effect * enrol
    top = smf.ols("effect_x_enrol ~ distance + educ + prior_earn", data=df).fit()
    bottom = smf.ols("enrol ~ distance + educ + prior_earn", data=df).fit()
    truth = top.params["distance"] / bottom.params["distance"]
    return df, float(truth)


def world_rd(seed: int, n: int = 40000) -> tuple[pd.DataFrame, float]:
    """A world with hidden motivation and a fuzzy cutoff at 25. Truth: compliers at the cutoff."""
    r = np.random.default_rng(seed)
    mot = r.normal(0, 1, n)
    prior = r.normal(30, 8, n)
    distance = r.uniform(1, 40, n)
    effect = 2.5 - 0.05 * (prior - 30) + 0.4 * mot
    pull = -0.6 + 0.8 * mot - 0.06 * (prior - 30) + r.normal(0, 1, n)
    eligible = (prior < 25).astype(int)
    index_no_elig = pull - 0.04 * distance
    enrol = (index_no_elig + 1.2 * eligible > 0).astype(int)
    earnings = 10 + 0.7 * prior + 2.0 * mot + effect * enrol + r.normal(0, 4, n)
    df = pd.DataFrame({"prior_earn": prior, "enrol": enrol, "earnings": earnings})
    switch = (index_no_elig + 1.2 > 0) & (index_no_elig <= 0)
    near = np.abs(prior - 25) < 1
    truth = effect[near & switch].mean()
    return df, float(truth)


if __name__ == "__main__":
    # each estimator asserted against its own target, on a world where its assumption holds
    for s in range(5):
        w, t = world_adjusted(s)
        assert recovers(estimate_adjusted(w, "earnings", "enrol", ["educ", "prior_earn"]), t), s
        w, t = world_iv(s)
        assert recovers(estimate_iv(w, "earnings", "enrol", ["educ", "prior_earn"]), t), s
        w, t = world_rd(s)
        assert recovers(estimate_rd(w, "earnings", "enrol"), t), s
    w, t = world_iv(0)
    assert not recovers(estimate_adjusted(w, "earnings", "enrol", ["educ", "prior_earn"]), t)
    print("each estimator recovers its own target on 5 seeds; OLS fails on the IV world")
