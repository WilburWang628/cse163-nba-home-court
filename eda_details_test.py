"""
CSE 163 Final Project: NBA home-court advantage.

Tests for the functions in eda_details.py.
Plotting functions and functions that only format text are not tested.
"""

import math

import pandas as pd
from scipy import stats

from eda_details import (aggregate_team_stats, calculate_differences,
                         welch_tests, t_ci, formal_tests,
                         shrink_alternative)


TEST_DATA = pd.DataFrame({
    'GAME_ID': [1, 1, 1, 1, 2, 2],
    'HOME': [True, True, False, False, True, False],
    'PERIOD': ['normal', 'normal', 'normal', 'normal',
               'covid_2021', 'covid_2021'],
    'GAME_TYPE': [2, 2, 2, 2, 4, 4],
    'FTA': [5, 3, 6, 4, 7, 5],
    'PF': [2, 1, 3, 2, 4, 3],
    'FGA': [10, 8, 12, 9, 15, 11]
})


def test_aggregate():
    '''
    Tests the aggregate_team_stats function.
    '''

    result = aggregate_team_stats(TEST_DATA)

    assert len(result) == 4
    assert list(result.columns) == [
        'GAME_ID', 'HOME', 'PERIOD', 'GAME_TYPE', 'FTA', 'PF', 'FGA']

    home = result[(result['GAME_ID'] == 1) & result['HOME']]
    assert home['FTA'].loc[home.index[0]] == 8
    assert home['PF'].loc[home.index[0]] == 3
    assert home['FGA'].loc[home.index[0]] == 18


def test_diff():
    '''
    Tests the calculate_differences function.
    '''

    team_stats = aggregate_team_stats(TEST_DATA)
    result = calculate_differences(team_stats)

    assert len(result) == 2

    game1 = result[result['GAME_ID'] == 1]
    assert game1['FTA_DIFF'].loc[game1.index[0]] == -2
    assert game1['PF_DIFF'].loc[game1.index[0]] == -2
    assert game1['FGA_DIFF'].loc[game1.index[0]] == -3


def make_period_games():
    """
    Returns a DataFrame of games built from TEST_DATA: the same six
    games for each period, once as regular season (GAME_TYPE 2) and once
    as playoffs (GAME_TYPE 4), so both game types have identical,
    hand-checkable results. HOME_TEAM_WINS is 1 when POINT_DIFF > 0.
    """
    diffs_by_period = {
        'normal': [1, 3, 5],
        'bubble': [0, 1, 2],
        'covid_2021': [4, 6, 8],
    }
    rows = []
    for game_type in [2, 4]:
        for period, diffs in diffs_by_period.items():
            for diff in diffs:
                rows.append({"PERIOD": period, "GAME_TYPE": game_type,
                             "FTA_DIFF": diff,
                             "PF_DIFF": diff})
    return pd.DataFrame(rows)


def is_close(a, b, tol=1e-6):
    """
    Returns True if numbers a and b differ by at most tol.
    """
    return abs(a - b) <= tol


def test_welch_tests():
    """
    Uses make_period_games. bubble [0, 1, 2] vs normal [1, 3, 5]: means
    1 and 3, variances 1 and 4, so the mean difference is -2,
    t = -2 / sqrt(1/3 + 4/3) = -2 / sqrt(5/3) and the sd ratio is 0.5.
    covid [4, 6, 8] vs normal: mean difference +3, variances 4 and 4,
    so t = 3 / sqrt(8/3). The normal mean (3) is positive, so p_shrink
    tests 'less'.
    """
    result = welch_tests(make_period_games())
    regular = result[(result["GAME_TYPE"] == 'regular season')
                     & (result['metric'] == 'FTA_DIFF')].set_index("period")

    bubble = regular.loc["bubble"]
    assert is_close(bubble["mean_diff"], -2.0)
    assert is_close(bubble["welch_t"], -2 / math.sqrt(5 / 3))
    assert is_close(bubble["sd_ratio"], 0.5)

    covid = regular.loc["covid_2021"]
    assert is_close(covid["welch_t"], 3 / math.sqrt(8 / 3))
    assert 0 <= bubble["levene_p"] <= 1
    assert bubble["alternative"] == 'less'
    assert 0 <= bubble["p_shrink"] <= 1


def test_t_ci():
    """
    For [1, 2, 3, 4, 5]: mean 3, variance 2.5, n 5, so the half-width is
    2.776445 (t critical value, 4 df) * sqrt(2.5 / 5).
    """
    low, high = t_ci([1, 2, 3, 4, 5])
    half = 2.776445 * math.sqrt(0.5)
    assert is_close(low, 3 - half, tol=1e-4)
    assert is_close(high, 3 + half, tol=1e-4)


def make_formal_games():
    """
    Returns 5 normal games per GAME_TYPE, plus bubble games with huge
    differences that formal_tests must ignore.
    """
    normal = {
        2: {'FTA_DIFF': [1, 2, 3, 4, 5],
            'PF_DIFF': [-2, -1, 0, 1, 2],
            'FGA_DIFF': [3, 3, 3, 3, 4]},
        4: {'FTA_DIFF': [2, 4, 6, 8, 10],
            'PF_DIFF': [-2, -1, 0, 1, 2],
            'FGA_DIFF': [-2, -1, 0, 1, 2]},
    }
    rows = []
    for game_type, cols in normal.items():
        for i in range(5):
            rows.append({'PERIOD': 'normal', 'GAME_TYPE': game_type,
                         'FTA_DIFF': cols['FTA_DIFF'][i],
                         'PF_DIFF': cols['PF_DIFF'][i],
                         'FGA_DIFF': cols['FGA_DIFF'][i]})
            rows.append({'PERIOD': 'bubble', 'GAME_TYPE': game_type,
                         'FTA_DIFF': 100, 'PF_DIFF': 100,
                         'FGA_DIFF': 100})
    return pd.DataFrame(rows)


def test_formal_tests():
    """
    Regular FTA [1..5]: mean 3, t = 3 / sqrt(0.5).
    Regular FGA [3, 3, 3, 3, 4]: mean 3.2, se 0.2, t = 16.
    Regular PF [-2..2]: mean 0, so t = 0 and p = 1.
    Holm multiplies the smallest p-value (regular FGA) by 6 tests.
    """
    out = formal_tests(make_formal_games())
    assert len(out) == 6

    out = out.set_index(['GAME_TYPE', 'metric'])
    fta = out.loc[('regular season', 'FTA_DIFF')]
    assert is_close(fta['t_stat'], 3 / math.sqrt(0.5))

    fga = out.loc[('regular season', 'FGA_DIFF')]
    assert is_close(fga['t_stat'], 16.0)
    assert is_close(fga['p_holm'], 6 * fga['p_value'])

    pf = out.loc[('regular season', 'PF_DIFF')]
    assert is_close(pf['t_stat'], 0.0)
    assert is_close(pf['p_value'], 1.0)


def test_shrink_direction():
    """
    PF_DIFF-like data: normal [-3, -2, -1] has mean -2 (home teams commit
    fewer fouls), bubble [-1, 0, 1] has mean 0, closer to 0. A shrinking
    gap here means a larger value, so the test must use 'greater', and
    p_shrink must equal scipy's one-sided Welch p-value with
    alternative='greater' (bubble mean - normal mean = +2, so it is
    below 0.5).
    """
    assert shrink_alternative(-2.0) == 'greater'
    assert shrink_alternative(1.0) == 'less'

    rows = []
    for game_type in [2, 4]:
        for period, diffs in [('normal', [-3, -2, -1]),
                              ('bubble', [-1, 0, 1]),
                              ('covid_2021', [-4, -2, 0])]:
            for diff in diffs:
                rows.append({'PERIOD': period, 'GAME_TYPE': game_type,
                             'FTA_DIFF': -diff, 'PF_DIFF': diff})
    result = welch_tests(pd.DataFrame(rows))
    pf = result[(result['GAME_TYPE'] == 'regular season')
                & (result['metric'] == 'PF_DIFF')].set_index('period')
    bubble = pf.loc['bubble']
    assert bubble['alternative'] == 'greater'
    assert is_close(bubble['mean_diff'], 2.0)
    expected = stats.ttest_ind([-1, 0, 1], [-3, -2, -1], equal_var=False,
                               alternative='greater').pvalue
    assert is_close(bubble['p_shrink'], expected)
    assert bubble['p_shrink'] < 0.5

    fta = result[(result['GAME_TYPE'] == 'regular season')
                 & (result['metric'] == 'FTA_DIFF')]
    assert set(fta['alternative']) == {'less'}


def main():
    test_aggregate()
    test_diff()
    test_formal_tests()
    test_t_ci()
    test_welch_tests()
    test_shrink_direction()

    print("All tests passed.")


if __name__ == '__main__':
    main()
