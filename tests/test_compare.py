from collections import OrderedDict

import numpy as np
from numpy.testing import assert_almost_equal
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from sksurv.compare import compare_survival
from sksurv.datasets import load_veterans_lung_cancer
from sksurv.testing import FixtureParameterFactory
from sksurv.util import Surv


def assert_stats_frame_equal(computed_stats, expected_stats):
    expected_stats.loc[:, "statistic"] = expected_stats["observed"] - expected_stats["expected"]
    assert_frame_equal(computed_stats, expected_stats)


def test_logrank_rossi(rossi):
    chisq, pval, stats, covar = compare_survival(rossi.y, rossi.x.loc[:, "race"], return_stats=True)

    expected_stats = pd.DataFrame(
        {
            "counts": np.array([53, 379], dtype=np.intp),
            "observed": np.array([12, 102]),
            "expected": np.array([14.709347908949, 99.2906520910509]),
        },
        index=pd.Index([0, 1], name="group", dtype=object),
    )
    assert_stats_frame_equal(stats, expected_stats)

    expected_var = np.array([[12.7417883289863, -12.7417883289863], [-12.7417883289863, 12.7417883289863]])
    assert_almost_equal(covar, expected_var)

    expected_chisq = 0.576101713683918
    expected_pval = 0.447844394252168

    assert chisq == pytest.approx(expected_chisq)
    assert pval == pytest.approx(expected_pval)


def test_logrank_veterans():
    X, y = load_veterans_lung_cancer()

    chisq, pval, stats, covar = compare_survival(y, X.loc[:, "Celltype"], return_stats=True)

    expected_stats = OrderedDict()
    expected_stats["counts"] = np.array([27, 27, 48, 35], dtype=np.intp)
    expected_stats["observed"] = np.array([26, 26, 45, 31], dtype=int)
    expected_stats["expected"] = [15.6937646143605, 34.5494783863493, 30.1020793268148, 47.6546776724754]
    expected_stats = pd.DataFrame(
        expected_stats,
        index=pd.Index(["adeno", "large", "smallcell", "squamous"], name="group"),
    )
    assert_stats_frame_equal(stats, expected_stats)

    expected_var = np.array(
        [
            [12.9661700605014, -4.07011754397142, -4.40872930298506, -4.48732321354496],
            [-4.07011754397142, 24.1990352938484, -7.81168661717217, -12.3172311327048],
            [-4.40872930298506, -7.81168661717217, 21.7542679406138, -9.53385202045655],
            [-4.48732321354496, -12.3172311327048, -9.53385202045655, 26.3384063667063],
        ]
    )
    assert_almost_equal(covar, expected_var)

    expected_chisq = 25.4037003457854
    expected_pval = 1.27124593900609e-05

    assert chisq == pytest.approx(expected_chisq)
    assert pval == pytest.approx(expected_pval)


class LogRankToyCases(FixtureParameterFactory):
    @property
    def time_1(self):
        return [12, 1, 6, 9, 7, 4, 13, 5, 2, 3]

    @property
    def time_2(self):
        return [12, 1, 2, 2, 7, 4, 1, 5, 2, 5]

    @property
    def two_groups(self):
        return np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    def data_two_groups_1(self):
        status = [False, True, True, False, False, False, True, False, True, True]
        y = Surv.from_arrays(status, self.time_1)

        expected_chisq = 0.0658861965695617
        expected_pval = 0.797423444741849
        return (y, self.two_groups), (expected_chisq, expected_pval)

    def data_two_groups_2(self):
        status = [False, False, True, False, False, False, True, False, True, True]
        y = Surv.from_arrays(status, self.time_1)

        expected_chisq = 0.843638413831986
        expected_pval = 0.358358251735077
        return (y, self.two_groups), (expected_chisq, expected_pval)

    def data_two_groups_3(self):
        status = [False, False, True, False, False, False, True, False, True, True]
        y = Surv.from_arrays(status, self.time_2)

        expected_chisq = 1.07692307692308
        expected_pval = 0.299386905803601
        return (y, self.two_groups), (expected_chisq, expected_pval)

    def data_two_groups_4(self):
        status = [False, False, True, True, False, False, False, True, False, True]
        y = Surv.from_arrays(status, self.time_2)

        expected_chisq = 0.0
        expected_pval = 1.0
        return (y, self.two_groups), (expected_chisq, expected_pval)

    def data_two_groups_5(self):
        status = [True, True, False, False, False, False, False, True, False, True]
        time = [12, 12, 2, 2, 7, 4, 1, 5, 2, 5]
        y = Surv.from_arrays(status, time)

        expected_chisq = 4.0
        expected_pval = 0.0455002638963585
        return (y, self.two_groups), (expected_chisq, expected_pval)

    def data_three_groups(self):
        time = [
            88,
            62,
            81,
            64,
            19,
            35,
            49,
            82,
            57,
            6,
            97,
            52,
            4,
            90,
            16,
            92,
            4,
            59,
            90,
            71,
            39,
            94,
            68,
            77,
            67,
            15,
            67,
            7,
            32,
            14,
            39,
            26,
            24,
            2,
            4,
            95,
            2,
            12,
            94,
            64,
            68,
            16,
            99,
            6,
            57,
            81,
            53,
            33,
            31,
            91,
            91,
        ]
        status = [
            False,
            False,
            True,
            False,
            False,
            False,
            True,
            True,
            True,
            True,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
            True,
            False,
            False,
            True,
            False,
            True,
            True,
            False,
            False,
            False,
            True,
            False,
            False,
            True,
            False,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            False,
            True,
            False,
            False,
        ]
        y = Surv.from_arrays(status, time)
        x = np.array(
            [
                1,
                13,
                1,
                1,
                13,
                4,
                1,
                4,
                4,
                4,
                1,
                4,
                13,
                4,
                4,
                1,
                13,
                4,
                4,
                4,
                4,
                13,
                4,
                13,
                1,
                4,
                4,
                13,
                13,
                4,
                13,
                13,
                1,
                4,
                4,
                4,
                13,
                4,
                13,
                4,
                13,
                13,
                13,
                1,
                13,
                13,
                1,
                13,
                13,
                13,
                13,
            ]
        )

        expected_chisq = 0.0398155305699465
        expected_pval = 0.980289085821579
        return (y, x), (expected_chisq, expected_pval)

    def data_four_groups(self):
        time = [
            95,
            54,
            94,
            72,
            52,
            68,
            53,
            53,
            21,
            69,
            58,
            67,
            65,
            22,
            95,
            78,
            86,
            18,
            35,
            43,
            72,
            88,
            24,
            53,
            3,
            41,
            36,
            3,
            55,
            89,
            53,
            8,
            13,
            94,
            12,
            64,
            9,
            56,
            8,
            7,
        ]
        status = [
            False,
            False,
            True,
            False,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            True,
            True,
            True,
            True,
            False,
            True,
            False,
            True,
            False,
            True,
            True,
            False,
            False,
            True,
            True,
            False,
            True,
            False,
            True,
            True,
            False,
            False,
            True,
            True,
            True,
            False,
        ]
        y = Surv.from_arrays(status, time)
        x = np.array(
            [
                3,
                3,
                2,
                -1,
                3,
                -1,
                2,
                0,
                -1,
                2,
                2,
                -1,
                -1,
                0,
                2,
                2,
                -1,
                -1,
                -1,
                3,
                -1,
                -1,
                2,
                -1,
                3,
                2,
                -1,
                2,
                0,
                2,
                2,
                2,
                2,
                3,
                -1,
                2,
                -1,
                2,
                2,
                2,
            ]
        )

        expected_chisq = 5.25844160740909
        expected_pval = 0.153821897350625
        return (y, x), (expected_chisq, expected_pval)


@pytest.mark.parametrize("inputs,expectation", LogRankToyCases().get_cases())
def test_toy_compare_survival(inputs, expectation):
    chisq, pval = compare_survival(*inputs)

    expected_chisq, expected_pval = expectation
    assert chisq == pytest.approx(expected_chisq)
    assert pval == pytest.approx(expected_pval)


class LogRankFailureCases(FixtureParameterFactory):
    def data_single_group(self):
        y = Surv.from_arrays([True] * 7, np.arange(1, 8))
        group = np.ones(7)

        err = pytest.raises(ValueError, match=r"At least two groups must be specified, but only one was provided\.")
        return (y, group), err

    def data_wrong_shape(self):
        y = Surv.from_arrays([True] * 7, np.arange(1, 8))
        group = np.empty((y.shape[0], 2, 4), dtype="str")
        group[:, 0, :] = "a"
        group[:, 1, :] = "b"

        err = pytest.raises(
            ValueError,
            match=r"Found array with dim 3(\. compare_survival expected <= 2"
            r"|, while dim <= 2 is required by compare_survival)\.",
        )
        return (y, group), err


@pytest.mark.parametrize("inputs,excepted_error", LogRankFailureCases().get_cases())
def test_compare_survival_failures(inputs, excepted_error):
    with excepted_error:
        compare_survival(*inputs)


# ---------------------------------------------------------------------------
# Fleming-Harrington G^{rho,gamma} weighted log-rank tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rho,gamma", [(0, 0), (0.0, 0.0)])
def test_fh_rho0_gamma0_matches_logrank(rho, gamma):
    """rho=0, gamma=0 must reproduce the standard log-rank test exactly."""
    X, y = load_veterans_lung_cancer()
    chisq_lr, pval_lr = compare_survival(y, X["Celltype"])
    chisq_fh, pval_fh = compare_survival(y, X["Celltype"], rho=rho, gamma=gamma)
    assert chisq_fh == pytest.approx(chisq_lr)
    assert pval_fh == pytest.approx(pval_lr)


def test_fh_toy_handcomputed_logrank():
    """Standard log-rank on a 6-obs balanced dataset matches hand-computed value.

    Group A: events at t=3,6,9; Group B: events at t=1,4,8.
    Hand-computed: chi2 = 529/1091.
    """
    t = np.array([3.0, 6.0, 9.0, 1.0, 4.0, 8.0])
    e = np.array([True] * 6)
    y = Surv.from_arrays(e, t)
    g = np.array([0, 0, 0, 1, 1, 1])

    chisq, pval = compare_survival(y, g, rho=0, gamma=0)
    assert chisq == pytest.approx(529 / 1091)


def test_fh_toy_handcomputed_prentice_wilcoxon():
    """Prentice-Wilcoxon (rho=1, gamma=0) matches hand-computed value.

    Same 6-obs balanced dataset as above.
    Hand-computed: chi2 = 9/22.
    """
    t = np.array([3.0, 6.0, 9.0, 1.0, 4.0, 8.0])
    e = np.array([True] * 6)
    y = Surv.from_arrays(e, t)
    g = np.array([0, 0, 0, 1, 1, 1])

    chisq, pval = compare_survival(y, g, rho=1, gamma=0)
    assert chisq == pytest.approx(9 / 22)


def test_fh_different_rho_give_different_statistics():
    """Different rho values produce different chi-square statistics."""
    X, y = load_veterans_lung_cancer()
    chisq_lr, _ = compare_survival(y, X["Celltype"], rho=0, gamma=0)
    chisq_pw, _ = compare_survival(y, X["Celltype"], rho=1, gamma=0)
    chisq_late, _ = compare_survival(y, X["Celltype"], rho=0, gamma=1)
    assert chisq_lr != pytest.approx(chisq_pw)
    assert chisq_lr != pytest.approx(chisq_late)
    assert chisq_pw != pytest.approx(chisq_late)


def test_fh_prentice_wilcoxon_veterans():
    """Prentice-Wilcoxon test on veterans lung cancer data gives known result."""
    X, y = load_veterans_lung_cancer()
    chisq, pval, stats, covar = compare_survival(y, X["Celltype"], rho=1, gamma=0, return_stats=True)

    assert chisq == pytest.approx(19.709622, abs=1e-4)
    assert pval == pytest.approx(1.94961589e-04, rel=1e-3)

    # observed counts are always unweighted raw event counts
    expected_observed = np.array([26, 26, 45, 31], dtype=int)
    np.testing.assert_array_equal(stats["observed"].values, expected_observed)


def test_fh_return_stats_weighted_statistic():
    """The 'statistic' column sums to 0 and equals (obs-exp) when rho=gamma=0."""
    X, y = load_veterans_lung_cancer()

    # Unweighted: statistic must equal observed - expected exactly
    _, _, stats_lr, _ = compare_survival(y, X["Celltype"], rho=0, gamma=0, return_stats=True)
    np.testing.assert_array_almost_equal(
        stats_lr["statistic"].values,
        stats_lr["observed"].values - stats_lr["expected"].values,
        decimal=10,
    )

    # Weighted: statistic != observed - expected (observed is raw, expected is weighted)
    _, _, stats_pw, _ = compare_survival(y, X["Celltype"], rho=1, gamma=0, return_stats=True)
    # Weighted score residuals must sum to zero
    assert stats_pw["statistic"].sum() == pytest.approx(0.0, abs=1e-10)
    # Known values for Prentice-Wilcoxon on this dataset
    np.testing.assert_array_almost_equal(
        stats_pw["statistic"].values,
        [5.259219, -7.918101, 9.419519, -6.760637],
        decimal=4,
    )


@pytest.mark.parametrize("rho,gamma", [(-1, 0), (0, -0.5), (-1, -1)])
def test_fh_negative_rho_gamma_raises(rho, gamma):
    """Negative rho or gamma must raise ValueError."""
    y = Surv.from_arrays([True] * 4, [1.0, 2.0, 3.0, 4.0])
    g = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError, match="rho and gamma must be non-negative"):
        compare_survival(y, g, rho=rho, gamma=gamma)


def test_fh_chi2_is_non_negative():
    """chi-square statistic must be >= 0 for all valid rho, gamma."""
    X, y = load_veterans_lung_cancer()
    for rho, gamma in [(0, 0), (1, 0), (0, 1), (1, 1), (0.5, 0.5)]:
        chisq, _ = compare_survival(y, X["Celltype"], rho=rho, gamma=gamma)
        assert chisq >= 0, f"chi2 < 0 for rho={rho}, gamma={gamma}"


def test_fh_pvalue_in_unit_interval():
    """p-value must lie in [0, 1] for all valid rho, gamma."""
    X, y = load_veterans_lung_cancer()
    for rho, gamma in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        _, pval = compare_survival(y, X["Celltype"], rho=rho, gamma=gamma)
        assert 0.0 <= pval <= 1.0, f"p not in [0,1] for rho={rho}, gamma={gamma}"
