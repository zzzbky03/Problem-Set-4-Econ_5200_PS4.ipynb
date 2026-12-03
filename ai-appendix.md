Model date：
GEMINI 3pro 12.2

*Version 1 prompt:*
[Prep] Act as an applied economist who has been asked to referee an impact evaluation for a foundation board.

[Request] I have three identification strategies on the same question: covariate adjustment, IV using distance to office, and RD on an eligibility cutoff. Write Python that runs a specification curve -- every reasonable combination of covariate set, bandwidth, and sample restriction -- and plots the resulting estimates ordered by magnitude with their confidence intervals, annotated by which choices produced each one.

[Iterate] numpy, pandas, statsmodels, matplotlib. Reuse my data frame and my estimator functions from src/identification.py.

[Mechanism Check] Explain what a specification curve can establish and what it cannot -- in particular why a curve that is mostly positive is not evidence that the effect is positive.

[Evaluate] Looking at my curve, which single analytical choice moves the estimate most? That is the assumption my report has to defend.
*Reply:*
### Referee Assessment: Specification Curves Across Multiple Identification Designs

Pooling **covariate adjustment**, **instrumental variables (IV)** on distance to office, and **regression discontinuity (RD)** around an eligibility cutoff inside a single specification curve requires care. Those estimators target different estimands—often an **average treatment effect (ATE)** or **average treatment effect on the treated (ATT)** versus a **local average treatment effect (LATE)** at a cutoff or for compliers—and rely on distinct identifying assumptions.

For a foundation board, treat a combined curve as a **sensitivity map across analytical choices**, not a single unified test of a homogeneous treatment effect.

---

### What a Specification Curve Can—and Cannot—Establish

* **What it can establish:**
* **Fragility vs. stability:** Whether point estimates and inference shift sharply across defensible choices (covariate sets, bandwidths, sample restrictions, design variants).
* **Decision-rule sensitivity:** Whether conclusions hold under stricter sample filters, narrower windows, or conservative clustering.
* **High-leverage modeling choices:** Which specific knobs account for the largest jumps in magnitude or precision.


* **What it cannot establish:**
* **Causal validity from sign alone:** A curve that is mostly positive (or mostly significant) is **not** proof of a positive causal effect. If every specification shares a common source of bias—such as unmeasured selection into eligibility, endogenous distance to office (e.g., sorting near offices by unobserved motivation), or violation of the exclusion restriction—then shifting bandwidths or covariates merely moves estimates around a **biased center**.
* **Equivalence of estimands:** Combining OLS, IV, and RD mixes different subpopulations and weighting schemes. A jump between an RD estimate near a cutoff and an IV estimate across a broader distance gradient can reflect **treatment effect heterogeneity** or **LATE vs. ATE differences** rather than specification error.
* **Uniform statistical validity:** Running dozens or hundreds of correlated specifications creates multiple-testing dynamics; treat p-values and confidence bands as descriptive diagnostics alongside core pre-specified or primary models.



---

### Identifying the Single Analytical Choice That Moves the Estimate Most

Once you generate the specification results table (`specs_df`), you can rank single choices directly by **average marginal shift** (comparing specifications that toggle one choice while holding other dimensions fixed, or via ANOVA / variance decomposition of `estimate` across choice indicators).

In an evaluation combining covariate adjustment, distance-to-office IV, and cutoff RD:

1. **The estimator / identification strategy itself** (or, within RD/IV, **bandwidth / sample restriction** around the cutoff or distance window) typically moves the point estimate most because it changes both the **identifying assumption** and the **effective estimation sample**.
2. **Your referee defense:** Isolate the top-moving choice in a dedicated table and prose block. State *why* it moves the estimate (e.g., narrowing RD bandwidth reduces bias at the cost of variance and shifts the local population; changing IV sample restrictions alters who counts as a complier) and defend why your preferred choice is credible rather than cherry-picked.

---

### Python Specification Curve (`numpy`, `pandas`, `statsmodels`, `matplotlib`)

Below is a self-contained script that imports `df` and your estimator functions from `src/identification.py`, loops over valid combinations of **strategy**, **covariate set**, **bandwidth**, and **sample restriction**, logs estimates and confidence intervals, ranks specifications by magnitude, and renders a two-panel specification curve with a choice indicator matrix.

> **Note on `src/identification.py` signatures:** Adjust the keyword arguments inside `run_spec()` if your existing functions in `src/identification.py` use different parameter names (for example, `fit_ols`, `fit_iv`, and `fit_rd`).

```python
from itertools import product
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reuse your existing DataFrame and estimator functions from src/identification.py
from src.identification import df, fit_iv, fit_ols, fit_rd


def apply_sample_restriction(data: pd.DataFrame, restriction: str) -> pd.DataFrame:
    """Apply named sample restrictions cleanly without mutating the source DataFrame."""
    out = data.copy()
    if restriction == "all_obs":
        return out
    if restriction == "non_missing_core":
        return out.dropna(subset=["y", "treated", "z_dist", "running_var"])
    if restriction == "baseline_eligible":
        return out[out["baseline_eligible"] == 1].copy()
    if restriction == "trimmed_distance_p95":
        cap = out["z_dist"].quantile(0.95)
        return out[out["z_dist"] <= cap].copy()
    raise ValueError(f"Unknown sample restriction: {restriction}")


def run_single_estimator(
    sub_df: pd.DataFrame,
    strategy: str,
    covariates: list[str],
    bandwidth: float | None,
) -> tuple[float, float, float]:
    """
    Dispatch to your src/identification.py estimators.
    Expected return from each helper: (estimate, se) or a dict/object with estimate & se.
    """
    if strategy == "covariate_adj":
        res = fit_ols(sub_df, outcome="y", treatment="treated", covariates=covariates)
    elif strategy == "iv_distance":
        res = fit_iv(
            sub_df,
            outcome="y",
            treatment="treated",
            instrument="z_dist",
            covariates=covariates,
        )
    elif strategy == "rd_cutoff":
        res = fit_rd(
            sub_df,
            outcome="y",
            running_var="running_var",
            cutoff=0.0,
            bandwidth=bandwidth,
            covariates=covariates,
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Normalize tuple (est, se) vs mapping/attribute result
    if isinstance(res, dict):
        est, se = float(res["estimate"]), float(res["se"])
    elif hasattr(res, "estimate") and hasattr(res, "se"):
        est, se = float(res.estimate), float(res.se)
    else:
        est, se = float(res[0]), float(res[1])

    z_crit = 1.959963984540054
    ci_low = est - z_crit * se
    ci_high = est + z_crit * se
    return est, ci_low, ci_high


def build_specification_curve(
    data: pd.DataFrame,
    strategies: list[str],
    covariate_sets: dict[str, list[str]],
    bandwidths: list[float | None],
    restrictions: list[str],
) -> pd.DataFrame:
    """Evaluate valid combinations across strategy, covariates, bandwidth, and sample."""
    rows = []
    spec_id = 0

    for strategy, (cov_name, cov_cols), bw, restriction in product(
        strategies, covariate_sets.items(), bandwidths, restrictions
    ):
        # RD uses numeric bandwidths; non-RD estimators do not use bandwidth windows
        if strategy == "rd_cutoff" and bw is None:
            continue
        if strategy != "rd_cutoff" and bw is not None:
            continue

        sub_df = apply_sample_restriction(data, restriction)
        if len(sub_df) < 20:
            continue

        try:
            est, ci_low, ci_high = run_single_estimator(sub_df, strategy, cov_cols, bw)
        except Exception as exc:
            rows.append(
                {
                    "spec_id": spec_id,
                    "strategy": strategy,
                    "cov_set": cov_name,
                    "bandwidth": "N/A" if bw is None else f"bw={bw:g}",
                    "restriction": restriction,
                    "n_obs": len(sub_df),
                    "estimate": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "error": str(exc),
                }
            )
            spec_id += 1
            continue

        rows.append(
            {
                "spec_id": spec_id,
                "strategy": strategy,
                "cov_set": cov_name,
                "bandwidth": "N/A" if bw is None else f"bw={bw:g}",
                "restriction": restriction,
                "n_obs": len(sub_df),
                "estimate": est,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "error": None,
            }
        )
        spec_id += 1

    curve_df = pd.DataFrame(rows).dropna(subset=["estimate", "ci_low", "ci_high"]).copy()
    curve_df = curve_df.sort_values("estimate", ascending=True).reset_index(drop=True)
    curve_df["rank"] = np.arange(len(curve_df))
    return curve_df


def summarize_biggest_mover(curve_df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank analytical choice dimensions by mean absolute deviation from the
    grand mean estimate to highlight which single choice moves estimates most.
    """
    grand_mean = curve_df["estimate"].mean()
    choice_cols = ["strategy", "cov_set", "bandwidth", "restriction"]
    summary_rows = []

    for col in choice_cols:
        grp = curve_df.groupby(col, observed=False)["estimate"].agg(["count", "mean", "std"])
        grp["abs_shift_from_grand_mean"] = (grp["mean"] - grand_mean).abs()
        grp["range_across_levels"] = grp["mean"].max() - grp["mean"].min()
        for level, r in grp.iterrows():
            summary_rows.append(
                {
                    "dimension": col,
                    "choice": str(level),
                    "n_specs": int(r["count"]),
                    "mean_estimate": float(r["mean"]),
                    "abs_shift_from_grand_mean": float(r["abs_shift_from_grand_mean"]),
                    "dim_range_min_to_max_mean": float(grp["range_across_levels"].iloc[0]),
                }
            )

    return pd.DataFrame(summary_rows).sort_values(
        ["dim_range_min_to_max_mean", "abs_shift_from_grand_mean"], ascending=False
    )


def plot_specification_curve(curve_df: pd.DataFrame, figsize: tuple[float, float] = (13, 8)) -> plt.Figure:
    """Plot ordered estimates with 95% CIs above an aligned choice-indicator panel."""
    choice_dimensions = [
        ("strategy", "Strategy"),
        ("cov_set", "Covariates"),
        ("bandwidth", "Bandwidth"),
        ("restriction", "Sample"),
    ]

    indicator_levels = []
    for col, dim_label in choice_dimensions:
        for val in curve_df[col].unique():
            indicator_levels.append((col, dim_label, val))

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=figsize,
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.8], "hspace": 0.08},
    )

    x = curve_df["rank"].to_numpy()
    est = curve_df["estimate"].to_numpy()
    yerr_low = est - curve_df["ci_low"].to_numpy()
    yerr_high = curve_df["ci_high"].to_numpy() - est

    # Color points by whether 95% CI excludes zero
    sig_mask = (curve_df["ci_low"] > 0) | (curve_df["ci_high"] < 0)
    ax_top.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0, zorder=1)

    ax_top.errorbar(
        x[~sig_mask],
        est[~sig_mask],
        yerr=[yerr_low[~sig_mask], yerr_high[~sig_mask]],
        fmt="o",
        color="#8C96A5",
        ecolor="#B8C0CC",
        elinewidth=1.0,
        markersize=4.5,
        capsize=0,
        label="95% CI includes 0",
        zorder=2,
    )
    ax_top.errorbar(
        x[sig_mask],
        est[sig_mask],
        yerr=[yerr_low[sig_mask], yerr_high[sig_mask]],
        fmt="o",
        color="#1B4F72",
        ecolor="#5DADE2",
        elinewidth=1.1,
        markersize=4.8,
        capsize=0,
        label="95% CI excludes 0",
        zorder=3,
    )

    ax_top.set_ylabel("Estimated Effect (95% CI)")
    ax_top.set_title("Specification Curve Across Identification Strategies and Modeling Choices")
    ax_top.legend(loc="upper left", frameon=True, fontsize=9)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)

    # Bottom panel: indicator ticks showing which choice produced each ranked estimate
    n_rows = len(indicator_levels)
    y_labels = []
    for row_idx, (col, dim_label, val) in enumerate(indicator_levels):
        y_pos = n_rows - 1 - row_idx
        y_labels.append(f"{dim_label}: {val}")
        active = (curve_df[col] == val).to_numpy()
        ax_bot.scatter(
            x[active],
            np.full(active.sum(), y_pos),
            marker="|",
            s=140,
            linewidths=1.8,
            color="#1B4F72",
        )

    ax_bot.set_yticks(np.arange(n_rows - 1, -1, -1))
    ax_bot.set_yticklabels(y_labels, fontsize=8.5)
    ax_bot.set_xlabel("Specification Rank (Ordered from Smallest to Largest Estimate)")
    ax_bot.set_ylim(-0.8, n_rows - 0.2)
    ax_bot.grid(axis="y", color="#EAECEE", linestyle="-", linewidth=0.6)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


if __name__ == "__main__":
    covariate_sets = {
        "none": [],
        "baseline": ["age", "educ_yrs", "prior_outcome"],
        "full": ["age", "educ_yrs", "prior_outcome", "household_inc", "urban"],
    }
    bandwidths = [None, 0.5, 1.0, 1.5]
    restrictions = ["all_obs", "non_missing_core", "baseline_eligible", "trimmed_distance_p95"]

    curve_df = build_specification_curve(
        data=df,
        strategies=["covariate_adj", "iv_distance", "rd_cutoff"],
        covariate_sets=covariate_sets,
        bandwidths=bandwidths,
        restrictions=restrictions,
    )

    mover_table = summarize_biggest_mover(curve_df)
    print("Top analytical choice dimensions by mean range across levels:")
    print(mover_table.to_string(index=False))

    fig = plot_specification_curve(curve_df)
    fig.savefig("specification_curve.png", dpi=300)
    plt.show()

```

---

### How to Read the Output for Your Referee Report

* **Top panel:** Shows whether positive estimates persist when you move from broad samples to tighter RD bandwidths or stricter eligibility filters, and how wide confidence intervals become as effective sample size shrinks.
* **Bottom panel:** Vertical ticks align directly under each point estimate so you can spot **clusters** (for example, whether RD estimates at small bandwidths sit at one end of the curve while covariate-adjusted OLS sits at another).
* **Mover ranking (`mover_table`):** Use `dim_range_min_to_max_mean` and `abs_shift_from_grand_mean` to pinpoint the single choice moving estimates most, then dedicate your methodological justification to defending that exact choice.


*Version 2 prompt:*
[Prep] Act as an applied economist who has been asked to referee an impact evaluation for a foundation board.

[Request] I have three identification strategies on the same question: covariate adjustment, IV using distance to office, and a FUZZY RD on an eligibility cutoff. My data frame is `df` with columns earnings (outcome, $1000s), enrol (0/1 treatment), distance (km, the instrument), prior_earn (running variable; workers BELOW 25 are eligible), educ, age, office (60 offices, an office-level earnings shock). Write Python that runs a specification curve over: covariate set (none / prior_earn / educ+age+prior_earn for adjustment and IV; none / educ+age for RD), RD bandwidth (0.5, 1, 1.5, 2 times the rdrobust MSE-optimal h; at 1x let rdrobust pick h and b itself), and sample restriction (all / age < 50 / drop top 1% of earnings). Plot the estimates ordered by magnitude with 95% CIs, coloured by design, with an indicator panel underneath showing which choices produced each one, and horizontal lines for my three true targets in `truth`.

[Iterate] numpy, pandas, statsmodels, matplotlib, plus rdrobust and linearmodels, which my module already uses. Reuse my estimator functions from src/identification.py: estimate_adjusted(df, outcome, treatment, covariates), estimate_iv(df, outcome, treatment, covariates, instrument="distance"), estimate_rd(df, outcome, treatment, covariates, running="prior_earn", cutoff=25, h=...). Each returns a dict with estimate, se, ci_low, ci_high, n. Do not re-implement them.

[Mechanism Check] Explain what a specification curve can establish and what it cannot -- in particular why a curve that is mostly positive is not evidence that the effect is positive.

[Evaluate] Looking at my curve, which single analytical choice moves the estimate most -- across designs, and within the RD design I chose? That is the assumption my report has to defend.

*Reply:*
### Referee Assessment: Multi-Design Specification Curve for a Foundation Board

When refereeing an evaluation that combines **covariate adjustment**, **instrumental variables (IV)** using `distance` to office, and a **fuzzy regression discontinuity (RD)** around a `prior_earn` eligibility cutoff of 25 (with `office` shocks across 60 offices), treat the specification curve as a **diagnostic sensitivity map across analytical choices**, not a single pooled test of one universal parameter.

Because your evaluation has three distinct identification strategies—and likely three distinct target parameters in `truth` (such as an average effect on the treated or population, a distance-instrumented local average treatment effect, and a cutoff-local average treatment effect)—plotting all three horizontal targets in `truth` makes clear that **cross-design differences can reflect estimand and subpopulation differences rather than specification error**.

---

### What a Specification Curve Can—and Cannot—Establish

#### What It Can Establish

* **Sensitivity to researcher degrees of freedom:** Shows how much estimates and 95% confidence intervals shift across covariate choices, bandwidth multipliers, and sample restrictions.
* **Bias–variance and sample-trimming trade-offs:** Reveals whether estimates blow up or shift when restricting to workers with age less than 50, trimming the top 1% of `earnings`, or shrinking the RD bandwidth (`0.5x` vs. `2x`).
* **Design-level clustering:** Shows whether covariate adjustment, IV, and fuzzy RD occupy distinct regions of the estimate distribution rather than converging tightly.

#### What It Cannot Establish: Why a Mostly Positive Curve Is Not Proof of a Positive Effect

A specification curve that is mostly positive—or mostly statistically significant—is **not** evidence that the causal effect is positive:

1. **Shared identification failure across specifications:** Varying covariates, bandwidths, or sample filters does not fix a broken identifying assumption. If `enrol` correlates with unobserved earnings ability or `office` shocks even after controlling for `educ`, `age`, and `prior_earn`, every covariate-adjusted regression can share the same upward bias.
2. **Exclusion-restriction and sorting threats in IV and fuzzy RD:** If workers living closer to an office differ in baseline skills, commuting costs, or labor market opportunities independently of enrollment, `distance` violates the exclusion restriction across all sample cuts. Likewise, in a fuzzy RD at `prior_earn` equal to 25, if workers or caseworkers manipulate `prior_earn` or if `office`-level shocks cluster near the cutoff, shifting bandwidths or trimming outliers merely shifts estimates around a **biased local center**.
3. **Different estimands and complier groups:** Covariate adjustment, distance IV, and cutoff RD generally weight different subpopulations and compliers. A positive curve driven largely by one design or broad sample may reflect selection or compositional weighting rather than a uniform causal gain from `enrol`.
4. **Multiple-testing illusion:** Evaluating dozens of correlated specifications increases the chance that some intervals exclude zero by chance; treat confidence intervals across the curve as descriptive diagnostics rather than simultaneous hypothesis tests.

---

### Which Single Analytical Choice Moves the Estimate Most?

Once you run the script below and inspect the choice-level dispersion table (`choice_impact_df`), two levels of your report must be defended explicitly:

1. **Across designs — the choice of identification strategy (`design`):**
Moving across covariate adjustment, distance IV, and fuzzy RD typically produces the largest jump in point estimates because each strategy imposes a **different identifying assumption** and targets a **different subpopulation / estimand** (and is compared against its corresponding entry in `truth`). Your report must defend why your primary design's identifying assumptions hold—especially given 60 `office` clusters and potential `office`-level earnings shocks.
2. **Within the fuzzy RD design — the bandwidth choice (`0.5x`, `1x`, `1.5x`, `2x` MSE-optimal `h`) or sample restriction:**
Within RD, scaling bandwidth away from the MSE-optimal window (`0.5x` vs. `2x`) directly governs the **bias–variance trade-off** and changes the effective window around `prior_earn` equal to 25 (while sample restrictions like age less than 50 or dropping the top 1% of `earnings` alter local composition and tail sensitivity). Your report must defend your chosen bandwidth and sample rule against concerns of local nonlinearity or sample selection near the cutoff.

---

### Python Code: Specification Curve & Choice-Movement Diagnostics

The script below reuses `df`, `truth`, `estimate_adjusted`, `estimate_iv`, and `estimate_rd` directly from `src/identification.py` without re-implementing them. It uses `rdrobust.rdbwselect` only to obtain the baseline MSE-optimal `h` needed to pass scaled bandwidths (`0.5 * h_opt`, `1.5 * h_opt`, `2.0 * h_opt`) into `estimate_rd`, while passing `h=None` at `1x` so `rdrobust` selects `h` and `b` itself.

```python
from itertools import product
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdrobust import rdbwselect

from src.identification import (
    df,
    estimate_adjusted,
    estimate_iv,
    estimate_rd,
    truth,
)

OUTCOME = "earnings"
TREATMENT = "enrol"
INSTRUMENT = "distance"
RUNNING = "prior_earn"
CUTOFF = 25.0


def restrict_sample(data: pd.DataFrame, restriction: str) -> pd.DataFrame:
    """Apply sample restrictions without mutating the input DataFrame."""
    sub = data.copy()
    if restriction == "all":
        return sub
    if restriction == "age_lt_50":
        return sub[sub["age"] < 50].copy()
    if restriction == "drop_top_1pct_earnings":
        thresh = sub[OUTCOME].quantile(0.99)
        return sub[sub[OUTCOME] <= thresh].copy()
    raise ValueError(f"Unknown sample restriction: {restriction}")


def get_mse_optimal_h(sub: pd.DataFrame, covs: list[str] | None) -> float:
    """Query rdrobust bandwidth selector so 0.5x, 1.5x, and 2x can be passed to estimate_rd."""
    cov_matrix = sub[covs] if covs else None
    bw_res = rdbwselect(
        y=sub[OUTCOME].to_numpy(),
        x=sub[RUNNING].to_numpy(),
        c=CUTOFF,
        fuzzy=sub[TREATMENT].to_numpy(),
        covs=cov_matrix.to_numpy() if cov_matrix is not None else None,
    )
    # Extract MSE-optimal h from rdrobust bandwidth selection output
    if hasattr(bw_res, "bws"):
        bws_arr = np.asarray(bw_res.bws, dtype=float)
        return float(bws_arr.ravel()[0])
    if isinstance(bw_res, dict) and "h" in bw_res:
        return float(np.asarray(bw_res["h"], dtype=float).ravel()[0])
    raise RuntimeError("Could not extract MSE-optimal h from rdbwselect result.")


def run_specification_curve(data: pd.DataFrame) -> pd.DataFrame:
    """Evaluate all valid combinations across design, covariates, RD bandwidth, and sample."""
    adj_iv_cov_sets = {
        "none": [],
        "prior_earn": ["prior_earn"],
        "educ+age+prior_earn": ["educ", "age", "prior_earn"],
    }
    rd_cov_sets = {
        "none": [],
        "educ+age": ["educ", "age"],
    }
    rd_bw_multipliers = [0.5, 1.0, 1.5, 2.0]
    restrictions = ["all", "age_lt_50", "drop_top_1pct_earnings"]

    records = []

    for restriction in restrictions:
        sub = restrict_sample(data, restriction)

        # 1. Covariate adjustment & IV
        for design in ["adjusted", "iv"]:
            for cov_label, covs in adj_iv_cov_sets.items():
                if design == "adjusted":
                    out = estimate_adjusted(sub, OUTCOME, TREATMENT, covs)
                else:
                    out = estimate_iv(sub, OUTCOME, TREATMENT, covs, instrument=INSTRUMENT)

                records.append(
                    {
                        "design": design,
                        "cov_set": cov_label,
                        "rd_bw": "none",
                        "sample": restriction,
                        "estimate": float(out["estimate"]),
                        "se": float(out["se"]),
                        "ci_low": float(out["ci_low"]),
                        "ci_high": float(out["ci_high"]),
                        "n": int(out["n"]),
                    }
                )

        # 2. Fuzzy RD
        for cov_label, covs in rd_cov_sets.items():
            h_opt = get_mse_optimal_h(sub, covs)
            for mult in rd_bw_multipliers:
                # At 1x, pass h=None so estimate_rd lets rdrobust choose h and b itself
                h_arg = None if np.isclose(mult, 1.0) else float(mult * h_opt)
                out = estimate_rd(
                    sub,
                    OUTCOME,
                    TREATMENT,
                    covs,
                    running=RUNNING,
                    cutoff=CUTOFF,
                    h=h_arg,
                )
                records.append(
                    {
                        "design": "rd",
                        "cov_set": cov_label,
                        "rd_bw": f"{mult:g}x",
                        "sample": restriction,
                        "estimate": float(out["estimate"]),
                        "se": float(out["se"]),
                        "ci_low": float(out["ci_low"]),
                        "ci_high": float(out["ci_high"]),
                        "n": int(out["n"]),
                    }
                )

    curve_df = pd.DataFrame(records)
    curve_df = curve_df.sort_values("estimate", ascending=True).reset_index(drop=True)
    curve_df["rank"] = np.arange(len(curve_df))
    return curve_df


def summarize_choice_impacts(curve_df: pd.DataFrame, within_rd: bool = False) -> pd.DataFrame:
    """Measure how much each analytical choice shifts mean estimates (spread across levels)."""
    target_df = curve_df[curve_df["design"] == "rd"].copy() if within_rd else curve_df.copy()
    grand_mean = target_df["estimate"].mean()
    dims = ["cov_set", "rd_bw", "sample"] if within_rd else ["design", "cov_set", "rd_bw", "sample"]

    rows = []
    for col in dims:
        grp = target_df.groupby(col, observed=False)["estimate"].agg(["count", "mean", "std"])
        spread = float(grp["mean"].max() - grp["mean"].min())
        for level, row in grp.iterrows():
            rows.append(
                {
                    "scope": "within_rd" if within_rd else "all_designs",
                    "dimension": col,
                    "choice": str(level),
                    "n_specs": int(row["count"]),
                    "mean_est": float(row["mean"]),
                    "abs_diff_from_mean": float(abs(row["mean"] - grand_mean)),
                    "dimension_mean_range": spread,
                }
            )

    return pd.DataFrame(rows).sort_values(
        ["dimension_mean_range", "abs_diff_from_mean"], ascending=False
    )


def extract_truth_lines(truth_obj: dict | list | tuple | np.ndarray) -> list[tuple[str, float]]:
    """Normalize truth container into (label, value) pairs for horizontal reference lines."""
    if isinstance(truth_obj, dict):
        return [(str(k), float(v)) for k, v in truth_obj.items()]
    return [(f"truth_{i + 1}", float(v)) for i, v in enumerate(truth_obj)]


def plot_curve(curve_df: pd.DataFrame, truth_obj) -> plt.Figure:
    """Plot ranked estimates with 95% CIs, truth lines, and choice-indicator panel."""
    palette = {
        "adjusted": "#1F77B4",
        "iv": "#D95F02",
        "rd": "#1B9E77",
    }
    truth_styles = ["--", ":", "-."]

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(13.5, 8.5),
        sharex=True,
        gridspec_kw={"height_ratios": [2.3, 1.9], "hspace": 0.08},
    )

    x = curve_df["rank"].to_numpy()
    est = curve_df["estimate"].to_numpy()
    yerr = np.vstack([est - curve_df["ci_low"].to_numpy(), curve_df["ci_high"].to_numpy() - est])

    # Plot estimates colored by identification design
    for design_name, grp in curve_df.groupby("design", observed=False):
        idx = grp["rank"].to_numpy()
        ax_top.errorbar(
            idx,
            grp["estimate"].to_numpy(),
            yerr=[
                grp["estimate"].to_numpy() - grp["ci_low"].to_numpy(),
                grp["ci_high"].to_numpy() - grp["estimate"].to_numpy(),
            ],
            fmt="o",
            markersize=4.8,
            elinewidth=1.1,
            capsize=0,
            color=palette.get(design_name, "#333333"),
            ecolor=palette.get(design_name, "#333333"),
            alpha=0.9,
            label=f"Design: {design_name}",
            zorder=3,
        )

    ax_top.axhline(0.0, color="#666666", linestyle="-", linewidth=0.8, alpha=0.6, zorder=1)

    # Horizontal lines for the three true targets in truth
    for idx_t, (t_label, t_val) in enumerate(extract_truth_lines(truth_obj)):
        ax_top.axhline(
            t_val,
            color="#222222",
            linestyle=truth_styles[idx_t % len(truth_styles)],
            linewidth=1.3,
            label=f"True target ({t_label}): {t_val:.3f}",
            zorder=2,
        )

    ax_top.set_ylabel("Estimated Effect on Earnings ($1000s)")
    ax_top.set_title("Specification Curve Across Designs, Covariates, Bandwidths, and Samples")
    ax_top.legend(loc="best", fontsize=8.5, ncol=2, frameon=True)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)

    # Bottom indicator panel
    choice_rows = [
        ("design", "Design", ["adjusted", "iv", "rd"]),
        ("cov_set", "Covariates", ["none", "prior_earn", "educ+age+prior_earn", "educ+age"]),
        ("rd_bw", "RD Bandwidth", ["none", "0.5x", "1x", "1.5x", "2x"]),
        ("sample", "Sample", ["all", "age_lt_50", "drop_top_1pct_earnings"]),
    ]

    indicators = []
    for col, prefix, ordered_vals in choice_rows:
        present = [v for v in ordered_vals if v in set(curve_df[col])]
        for v in present:
            indicators.append((col, f"{prefix}: {v}", v))

    n_ind = len(indicators)
    for row_i, (col, row_label, val) in enumerate(indicators):
        y_pos = n_ind - 1 - row_i
        mask = (curve_df[col] == val).to_numpy()
        ax_bot.scatter(
            x[mask],
            np.full(mask.sum(), y_pos),
            marker="|",
            s=130,
            linewidths=1.8,
            color=palette.get(val, "#2C3E50"),
        )

    ax_bot.set_yticks(np.arange(n_ind - 1, -1, -1))
    ax_bot.set_yticklabels([lbl for _, lbl, _ in indicators], fontsize=8.5)
    ax_bot.set_xlabel("Specification Rank (Ordered from Lowest to Highest Point Estimate)")
    ax_bot.set_ylim(-0.8, n_ind - 0.2)
    ax_bot.grid(axis="y", color="#E5E7EB", linestyle="-", linewidth=0.6)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    curve_df = run_specification_curve(df)

    overall_movers = summarize_choice_impacts(curve_df, within_rd=False)
    rd_movers = summarize_choice_impacts(curve_df, within_rd=True)

    print("=== Biggest Movers Across All Designs ===")
    print(overall_movers.to_string(index=False))
    print("\n=== Biggest Movers Within Fuzzy RD ===")
    print(rd_movers.to_string(index=False))

    fig = plot_curve(curve_df, truth)
    fig.savefig("specification_curve_evaluation.png", dpi=300)
    plt.show()

```


*What I changed:*

Version 1 to version 2:
- Gave my real column names, because v1 made up names like y, treated and z_dist.
- Gave my real function names from src/identification.py, because v1 assumed fit_ols, fit_iv and fit_rd.
- Said the RD is fuzzy and eligible is below 25.
- Asked for bandwidths as multiples of the MSE-optimal h, because v1 used fixed values.
- Listed my own sample restrictions, because v1's "baseline_eligible" would remove one side of the cutoff.
- Asked it to use my functions' CIs, because v1 rebuilt them as estimate ± 1.96 se, which is wrong for the RD robust CI.

Changes I made to the v2 code:
- Removed "from src.identification import df, truth", because df and truth live in the notebook.
- Used h from my main RD fit times 0.5, 1.5 and 2 instead of re-selecting h in every subsample.
- Replaced the helper functions with simple loops.
- Rejected its answer that the design choice moves the estimate most; my curve shows it's whether prior_earn is controlled.
