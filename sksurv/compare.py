from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.utils.validation import check_array

from .util import check_array_survival

__all__ = ["compare_survival"]


def compare_survival(y, group_indicator, return_stats=False, rho=0, gamma=0):
    """Compare survival functions of two or more groups using the weighted log-rank test.

    The test uses the Fleming-Harrington G^{rho,gamma} weight function
    :math:`W(t) = \\hat{S}(t-)^\\rho (1 - \\hat{S}(t-))^\\gamma`, where
    :math:`\\hat{S}` is the pooled Kaplan-Meier estimator.  Setting
    ``rho=0, gamma=0`` (default) gives the standard unweighted log-rank test.

    The null hypothesis is that the survival functions of all groups are
    identical. The test statistic is approximately chi-squared distributed with
    :math:`K-1` degrees of freedom, where :math:`K` is the number of groups.

    Parameters
    ----------
    y : structured array, shape = (n_samples,)
        A structured array with two fields. The first field is a boolean
        where ``True`` indicates an event and ``False`` indicates
        right-censoring. The second field is a float with the time of event
        or time of censoring.

    group_indicator : array-like, shape = (n_samples,)
        Group membership of each sample.

    return_stats : bool, optional, default: False
        Whether to return a data frame with statistics for each group and the
        covariance matrix of the test statistic.

    rho : float, optional, default: 0
        Power of :math:`\\hat{S}(t-)` in the Fleming-Harrington weight.
        ``rho=0`` (default) gives weight 1 at early times; ``rho=1`` gives
        the Prentice-Wilcoxon weighting (downweights late differences).

    gamma : float, optional, default: 0
        Power of :math:`(1 - \\hat{S}(t-))` in the Fleming-Harrington weight.
        ``gamma=1`` upweights late differences.  ``rho=0, gamma=1`` is the
        complement to ``rho=1, gamma=0``.

    Returns
    -------
    chisq : float
        The test statistic.

    pvalue : float
        The two-sided p-value with :math:`K-1` degrees of freedom.

    stats : pandas.DataFrame, optional
        A DataFrame with summary statistics for each group, including the
        number of samples, observed events, expected events, and the
        weighted test statistic.  Only returned if ``return_stats=True``.

    covariance : ndarray, shape=(n_groups, n_groups), optional
        The covariance matrix of the weighted test statistic.  Only returned
        if ``return_stats=True``.

    See Also
    --------
    kaplan_meier_estimator : Kaplan-Meier estimator used for pooled weights.

    References
    ----------
    .. [1] Fleming, T. R. and Harrington, D. P. (1991). *Counting Processes
           and Survival Analysis*. Wiley.

    .. [2] Harrington, D. P. and Fleming, T. R. (1982). A class of rank test
           procedures for censored survival data. *Biometrika*, 69(3), 553–566.

    .. [3] Fleming, T. R. and Harrington, D. P. (1981). A class of hypothesis
           tests for one and two sample censored survival data.
           *Communications in Statistics*, 10(8), 763–794.

    Examples
    --------
    Standard log-rank test (rho=0, gamma=0 — the default):

    >>> from sksurv.datasets import load_whas500
    >>> from sksurv.compare import compare_survival
    >>> X, y = load_whas500()
    >>> chisq, pval = compare_survival(y, X["gender"])

    Prentice-Wilcoxon test (rho=1, gamma=0 — upweights early differences):

    >>> chisq_pw, pval_pw = compare_survival(y, X["gender"], rho=1)

    Return per-group statistics:

    >>> chisq, pval, stats, cov = compare_survival(
    ...     y, X["gender"], return_stats=True, rho=0, gamma=1
    ... )
    """
    if rho < 0 or gamma < 0:
        raise ValueError("rho and gamma must be non-negative.")

    event, time = check_array_survival(group_indicator, y)
    group_indicator = check_array(
        group_indicator,
        dtype="O",
        ensure_2d=False,
        estimator="compare_survival",
        input_name="group_indicator",
    )

    n_samples = time.shape[0]
    groups, group_counts = np.unique(group_indicator, return_counts=True)
    n_groups = groups.shape[0]
    if n_groups == 1:
        raise ValueError("At least two groups must be specified, but only one was provided.")

    # sort descending so we can process from latest to earliest event time
    o = np.argsort(-time, kind="mergesort")
    x = group_indicator[o]
    event = event[o]
    time = time[o]

    # --- pooled Kaplan-Meier for Fleming-Harrington weights -----------------
    # Only needed when rho != 0 or gamma != 0.
    if rho != 0 or gamma != 0:
        pooled_km = _pooled_km_before(event, time)  # S(t-) at each sorted index
    else:
        pooled_km = None

    # --- accumulate sufficient statistics -----------------------------------
    at_risk = np.zeros(n_groups, dtype=int)
    observed_raw = np.zeros(n_groups, dtype=int)    # unweighted event counts (for stats table)
    w_observed = np.zeros(n_groups, dtype=float)    # Σ W_j * O_kj
    w_expected = np.zeros(n_groups, dtype=float)    # Σ W_j * E_kj
    covar = np.zeros((n_groups, n_groups), dtype=float)

    covar_indices = np.diag_indices(n_groups)

    k = 0
    while k < n_samples:
        ti = time[k]
        total_events = 0
        k_start = k
        events_by_group = np.zeros(n_groups, dtype=int)

        while k < n_samples and ti == time[k]:
            idx = np.searchsorted(groups, x[k])
            if event[k]:
                observed_raw[idx] += 1
                events_by_group[idx] += 1
                total_events += 1
            at_risk[idx] += 1
            k += 1

        if total_events != 0:
            total_at_risk = k  # cumulative count (descending sort)

            # Fleming-Harrington weight W(t) = S(t-)^rho * (1-S(t-))^gamma
            if pooled_km is not None:
                s_before = pooled_km[k_start]  # S(t-) — left-continuous
                w = (s_before**rho) * ((1.0 - s_before) ** gamma)
            else:
                w = 1.0

            w2 = w * w
            ratio = total_events / total_at_risk
            w_observed += w * events_by_group
            w_expected += w * at_risk * ratio

            if total_at_risk > 1:
                multiplier = w2 * total_events * (total_at_risk - total_events) / (
                    total_at_risk * (total_at_risk - 1)
                )
                temp = at_risk * multiplier
                covar[covar_indices] += temp
                covar -= np.outer(temp, at_risk) / total_at_risk

    df = n_groups - 1
    zz = (w_observed - w_expected)[:df]
    chisq = np.linalg.solve(covar[:df, :df], zz).dot(zz)
    pval = stats.chi2.sf(chisq, df)

    if return_stats:
        table = OrderedDict()
        table["counts"] = group_counts
        table["observed"] = observed_raw
        table["expected"] = w_expected
        table["statistic"] = w_observed - w_expected
        table = pd.DataFrame.from_dict(table)
        table.index = pd.Index(groups, name="group")
        return chisq, pval, table, covar

    return chisq, pval


def _pooled_km_before(event, time):
    """Return pooled Kaplan-Meier S(t-) for each observation.

    ``event`` and ``time`` are sorted in *descending* order of time (index 0
    is the latest event, index n-1 is the earliest).  We process in ascending
    order (from i=n-1 back to i=0) to compute the KM step by step, assigning
    to each observation the left-continuous survival S(t-) — the KM value
    just *before* the jump at time t.

    Returns
    -------
    ndarray, shape=(n_samples,)
        S(t-) for each observation in the (descending) input order.
    """
    n = len(time)
    s_before = np.ones(n)

    s = 1.0          # KM survival starts at 1 (before any events)
    n_risk = n       # at the earliest time, everyone is at risk

    i = n - 1        # start from the earliest time (back of descending array)
    while i >= 0:
        ti = time[i]

        # Collect all observations tied at time ti (ascending scan of the
        # descending array, so j decreases toward 0)
        j = i
        d = 0   # events at ti
        cnt = 0  # observations at ti
        while j >= 0 and time[j] == ti:
            if event[j]:
                d += 1
            cnt += 1
            j -= 1

        # Assign S(ti-) to every observation at time ti
        for idx in range(j + 1, i + 1):
            s_before[idx] = s

        # KM update: S(ti) = S(ti-) * (1 - d / n_risk)
        if d > 0:
            s = s * (1.0 - d / n_risk)

        # Observations at ti leave the risk set (both events and censored)
        n_risk -= cnt
        i = j

    return s_before
