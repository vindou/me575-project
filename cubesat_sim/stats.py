"""Statistics of experiment datasets (lists of run rows; see runner.py).

Definitions (docs/experiment_metrics.md has the formulas):

- A run FAILED if it did not complete (status other than "ok"), produced non-finite
  values, or violated an actuator constraint. Failed runs are never dropped silently:
  every summary reports n_runs, n_failed and, per metric, the number of values that
  entered the statistic (n) and the number that were undefined (n_undefined, e.g. the
  settling time of a run that did not settle).
- Moments and quantiles of a metric use the completed runs with a defined value.
- Rates (settled, bounded, ...) use ALL runs in the denominator; a failed run counts as
  not settled and not bounded.
- Intervals: a Student-t interval for a mean, a Wilson score interval for a rate, a
  percentile bootstrap for any other statistic. They describe the variation over the
  replications or sampled conditions of the group and nothing else.
"""
import math

import numpy as np
from scipy import stats as _scipy

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def is_failed(row):
    return (row.get("status") != "ok" or not _true(row.get("finite"))
            or not _true(row.get("constraints_ok")))


def _true(value):
    return value is True or value == 1 or (isinstance(value, str) and value.lower() == "true")


# Engineering performance objectives of the benchmark (docs/experiment_metrics.md,
# Section 5). The same scales normalize the tuning objective (config/tuning/objective.yaml).
OBJECTIVES = {"ss_rms_error_m": 0.010, "ss_rms_velocity_m_s": 0.001,
              "overshoot_fraction": 0.05}
OUTCOMES = ("invalid", "unbounded", "bounded", "settled", "objectives_met")


def classify(row, objectives=None):
    """Outcome of one run as nested levels, each requiring the previous one:

      invalid         the run did not complete, is not finite or broke an actuator limit
      unbounded       numerically valid and physically admissible, nothing more
      bounded         and the error stayed inside the empirical bounds (metrics.bounded)
      settled         and the settling band was entered and held (metrics.settled)
      objectives_met  and every objective is met: steady-state RMS error and velocity and
                      overshoot at most the values of `objectives` (default OBJECTIVES)

    Returns {"valid", "objectives_met", "outcome"}. A valid run is not a successful one.
    """
    objectives = OBJECTIVES if objectives is None else objectives
    valid = not is_failed(row)
    bounded = valid and _true(row.get("bounded"))
    settled = bounded and _true(row.get("settled"))
    met = settled and all(math.isfinite(number(row.get(k))) and number(row.get(k)) <= limit
                          for k, limit in objectives.items())
    return {"valid": valid, "objectives_met": met,
            "outcome": OUTCOMES[valid + bounded + settled + met]}


def number(value):
    """A float, or NaN for None, empty strings, booleans stay 0 / 1."""
    if value is None or value == "":
        return math.nan
    if isinstance(value, str):
        if value.lower() in ("true", "false"):
            return float(value.lower() == "true")
        try:
            return float(value)
        except ValueError:
            return math.nan
    return float(value)


def cvar(values, tail_fraction=0.2, upper=True):
    """Mean of the worst ceil(tail_fraction * n) values (largest if upper)."""
    values = np.sort(np.asarray(values, dtype=float))
    k = max(1, math.ceil(tail_fraction * values.size - 1e-12))
    return float(np.mean(values[-k:] if upper else values[:k]))


def mean_interval(values, confidence=0.95):
    """Student-t confidence interval of the mean; (nan, nan) for fewer than 2 values."""
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return math.nan, math.nan
    half = _scipy.t.ppf(0.5 + confidence / 2.0, values.size - 1) \
        * np.std(values, ddof=1) / math.sqrt(values.size)
    return float(np.mean(values) - half), float(np.mean(values) + half)


def rate_interval(successes, n, confidence=0.95):
    """Wilson score interval of a proportion."""
    if n == 0:
        return math.nan, math.nan
    z = _scipy.norm.ppf(0.5 + confidence / 2.0)
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def bootstrap_interval(values, statistic=np.median, confidence=0.95, resamples=2000, seed=0):
    """Percentile bootstrap interval of statistic(values)."""
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(resamples, values.size))
    estimates = np.array([statistic(values[row]) for row in draws])
    lo, hi = np.quantile(estimates, [0.5 - confidence / 2.0, 0.5 + confidence / 2.0])
    return float(lo), float(hi)


def describe(values, tail_fraction=0.2):
    """Statistics of one sample. NaN entries are counted (n_undefined) and left out."""
    values = np.asarray([number(v) for v in values], dtype=float)
    defined = values[np.isfinite(values)]
    out = {"n": int(defined.size), "n_undefined": int(values.size - defined.size)}
    names = ("mean", "std", "ci_low", "ci_high", "min", "max", "cvar",
             *[f"q{int(round(100 * q)):02d}" for q in QUANTILES])
    if defined.size == 0:
        return {**out, **{name: math.nan for name in names}}
    lo, hi = mean_interval(defined)
    out.update(mean=float(np.mean(defined)),
               std=float(np.std(defined, ddof=1)) if defined.size > 1 else math.nan,
               ci_low=lo, ci_high=hi, min=float(np.min(defined)), max=float(np.max(defined)),
               cvar=cvar(defined, tail_fraction))
    for q in QUANTILES:
        out[f"q{int(round(100 * q)):02d}"] = float(np.quantile(defined, q))
    return out


def groups(rows, by):
    """{key tuple: [rows]} in order of first appearance."""
    out = {}
    for row in rows:
        out.setdefault(tuple(row.get(k) for k in by), []).append(row)
    return out


def aggregate_replications(rows, metrics, unit=("controller", "family", "condition",
                                                "replicate"),
                           rates=("valid", "bounded", "settled", "objectives_met")):
    """First level of a nested aggregation: one row per environmental realization.

    The runs of a unit (default: one controller design on one condition and one
    environment replicate) differ only in the controller's own random seed. For each
    metric the unit row holds the mean over those runs, J_i = (1 / R_i) sum_r J_ir, over
    the runs with a defined value, with `<metric>__n_seeds` and the within-unit standard
    deviation `<metric>__seed_std` (NaN for one run). Rates become the fraction of the
    unit's runs with the flag true; failed runs count as false and `n_failed` is kept.
    Columns that are equal in all runs of the unit are copied.

    The unit rows are then the observations for statistics across environments
    (summarize, paired_differences): a controller with five seeds does not count five
    times, and its seed-to-seed variation does not pass for environmental variation.
    """
    out = []
    for key, members in groups(rows, unit).items():
        record = {k: v for k, v in members[0].items()
                  if all(m.get(k) == v for m in members)}
        record.update(dict(zip(unit, key)))
        ok = [m for m in members if not is_failed(m)]
        record.update(n_seeds=len(members), n_failed=len(members) - len(ok),
                      status="ok" if ok else "failed", finite=bool(ok),
                      constraints_ok=bool(ok))
        for rate in rates:
            record[rate] = sum(_true(m.get(rate)) for m in ok) / len(members)
        for metric in metrics:
            values = np.asarray([number(m.get(metric)) for m in ok], dtype=float)
            values = values[np.isfinite(values)]
            record[metric] = float(np.mean(values)) if values.size else math.nan
            record[f"{metric}__n_seeds"] = int(values.size)
            record[f"{metric}__seed_std"] = float(np.std(values, ddof=1)) \
                if values.size > 1 else math.nan
        out.append(record)
    return out


def cluster_bootstrap(rows, metric, cluster=("condition", "replicate"), statistic=np.mean,
                      confidence=0.95, resamples=2000, seed=0):
    """Percentile bootstrap interval of statistic(values of metric) that resamples whole
    clusters (default: environmental realizations) with replacement, keeping the runs of
    a cluster together. Runs within a cluster are correlated (same scenario, same noise),
    so they are not resampled as independent observations. Undefined values are left out
    of the statistic. Returns (estimate, low, high)."""
    clusters = [np.asarray([number(m.get(metric)) for m in members], dtype=float)
                for members in groups(rows, cluster).values()]
    clusters = [c[np.isfinite(c)] for c in clusters]
    everything = np.concatenate(clusters) if clusters else np.array([])
    if everything.size == 0:
        return math.nan, math.nan, math.nan
    estimate = float(statistic(everything))
    if len(clusters) < 2:
        return estimate, math.nan, math.nan
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(resamples):
        picked = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters),
                                                                   len(clusters))])
        if picked.size:
            estimates.append(statistic(picked))
    lo, hi = np.quantile(estimates, [0.5 - confidence / 2.0, 0.5 + confidence / 2.0])
    return estimate, float(lo), float(hi)


def risk_levels(rows, metric, unit=("condition", "replicate"), tail_fraction=0.2, weight=0.3):
    """Mean and tail risk of a lower-is-better metric at the two levels of a nested
    design, for the runs of ONE controller design:

      run level       every stochastic run is an observation: CVaR over individual runs
                      (how bad a single execution can be)
      scenario level  runs are first averaged within each unit (environment), then CVaR
                      over the unit means (how bad the expected performance is in the
                      worst environments)

    Each level reports n, mean, cvar and the combination (1 - weight) mean + weight cvar.
    Undefined values are left out and counted (n_undefined)."""
    values = np.asarray([number(m.get(metric)) for m in rows], dtype=float)
    means = []
    for members in groups(rows, unit).values():
        v = np.asarray([number(m.get(metric)) for m in members], dtype=float)
        v = v[np.isfinite(v)]
        if v.size:
            means.append(float(np.mean(v)))
    out = {}
    for name, sample in (("run", values[np.isfinite(values)]), ("scenario", np.asarray(means))):
        if sample.size == 0:
            out[name] = {"n": 0, "mean": math.nan, "cvar": math.nan, "risk": math.nan}
            continue
        tail = cvar(sample, tail_fraction)
        out[name] = {"n": int(sample.size), "mean": float(np.mean(sample)), "cvar": tail,
                     "risk": float((1.0 - weight) * np.mean(sample) + weight * tail)}
    out["run"]["n_undefined"] = int(values.size - out["run"]["n"])
    return out


def summarize(rows, by, metrics, rates=("settled", "bounded", "objectives_met"),
              tail_fraction=0.2):
    """One row per group: the group's keys, n_runs, n_failed, failure_rate, for every
    rate `<rate>__rate`, `__ci_low`, `__ci_high` (all runs in the denominator) and for
    every metric `<metric>__<statistic>` (describe) over the runs that did not fail."""
    out = []
    for key, members in groups(rows, by).items():
        ok = [row for row in members if not is_failed(row)]
        record = dict(zip(by, key))
        record.update(n_runs=len(members), n_failed=len(members) - len(ok),
                      failure_rate=(len(members) - len(ok)) / len(members))
        for rate in rates:
            # a rate column holds a flag, or a fraction after aggregate_replications
            successes = sum(number(row.get(rate)) if not isinstance(row.get(rate), bool)
                            and isinstance(row.get(rate), (int, float))
                            else _true(row.get(rate)) for row in ok)
            lo, hi = rate_interval(successes, len(members))
            record.update({f"{rate}__rate": successes / len(members),
                           f"{rate}__ci_low": lo, f"{rate}__ci_high": hi})
        for metric in metrics:
            for name, value in describe([row.get(metric) for row in ok],
                                        tail_fraction).items():
                record[f"{metric}__{name}"] = value
        out.append(record)
    return out


def paired_differences(rows, metric, factor, a, b, pair_by, by=()):
    """Differences metric(factor = b) - metric(factor = a) between runs that agree in
    every column of pair_by (e.g. condition, replicate, controller, controller_seed),
    summarized per group `by`.

    Returns rows with n_pairs (both values defined), n_incomplete (a pair with a failed
    run or an undefined value, reported and not used), the statistics of the differences
    (describe), the fraction of pairs with a negative difference (b lower than a) and
    the p-value of a two-sided sign test.
    """
    out = []
    for key, members in groups(rows, by).items():
        pairs = {}
        for row in members:
            if row.get(factor) in (a, b):
                pairs.setdefault(tuple(row.get(k) for k in pair_by), {})[row.get(factor)] = row
        differences, incomplete = [], 0
        for pair in pairs.values():
            if a not in pair or b not in pair:
                incomplete += 1
                continue
            va = math.nan if is_failed(pair[a]) else number(pair[a].get(metric))
            vb = math.nan if is_failed(pair[b]) else number(pair[b].get(metric))
            if math.isfinite(va) and math.isfinite(vb):
                differences.append(vb - va)
            else:
                incomplete += 1
        record = dict(zip(by, key))
        record.update(metric=metric, a=a, b=b, n_pairs=len(differences),
                      n_incomplete=incomplete)
        summary = describe(differences)
        record.update({k: v for k, v in summary.items() if k not in ("n", "n_undefined")})
        d = np.asarray(differences)
        lower, higher = int(np.sum(d < 0)), int(np.sum(d > 0))
        record["fraction_b_lower"] = lower / d.size if d.size else math.nan
        record["sign_test_p"] = float(_scipy.binomtest(lower, lower + higher, 0.5).pvalue) \
            if lower + higher else math.nan
        out.append(record)
    return out


def add_degradation(rows, metrics, pair_by=("controller", "family", "replicate",
                                             "controller_seed")):
    """Add `<metric>__delta` (value - baseline) and `<metric>__ratio` (value / baseline)
    to every row, the baseline being the run of the baseline condition that agrees in
    pair_by. NaN where there is no baseline run, it failed, or a value is undefined
    (ratio also where the baseline is 0). Returns the number of rows without a baseline."""
    baseline = {tuple(row.get(k) for k in pair_by): row
                for row in rows if _true(row.get("is_baseline"))}
    missing = 0
    for row in rows:
        reference = baseline.get(tuple(row.get(k) for k in pair_by))
        usable = reference is not None and not is_failed(reference) and not is_failed(row)
        missing += reference is None
        for metric in metrics:
            value = number(row.get(metric)) if usable else math.nan
            base = number(reference.get(metric)) if usable else math.nan
            row[f"{metric}__delta"] = value - base
            row[f"{metric}__ratio"] = value / base if base not in (0.0,) and \
                math.isfinite(base) else math.nan
    return missing


def outcome_summary(rows, metric=None):
    """Failure-aware counts of a set of runs (or unit rows): every row is counted once, by
    the highest outcome level it reached, so the counts add up to `attempted`.

      attempted, invalid (not completed, non-finite or actuator limit broken),
      left_bounds, bounded_not_settled, settled_not_objectives, objectives_met

    With `metric` (for example the scalar objective "J"), also `metric_defined`: the
    number of rows with a finite value, which is the denominator of any statistic of that
    metric, and `metric_undefined_by_outcome`: where the missing values are. An undefined
    value is a missing observation, never a favourable one."""
    names = {"invalid": "invalid", "unbounded": "left_bounds", "bounded": "bounded_not_settled",
             "settled": "settled_not_objectives", "objectives_met": "objectives_met"}
    out = {"attempted": len(rows), **{v: 0 for v in names.values()}}
    missing = {}
    for row in rows:
        outcome = row.get("outcome") or classify(row)["outcome"]
        out[names[outcome]] += 1
        if metric is not None and not math.isfinite(number(row.get(metric))):
            missing[names[outcome]] = missing.get(names[outcome], 0) + 1
    if metric is not None:
        out["metric_defined"] = len(rows) - sum(missing.values())
        out["metric_undefined_by_outcome"] = missing
    return out
