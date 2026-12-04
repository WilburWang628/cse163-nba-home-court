'''
CSE 163 Final Project: NBA home-court advantage.
This file takes in a data frame of NBA game details, explores the statistics
of player performance based on free throw percentage(FTA),
personal fouls (PF), field goal percentage(FGA), and field goals made(MIN).
And generates two figures about free throw difference in home-court and
non-home-court, and free throw distribution by periods.
'''


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats
from statsmodels.stats.multitest import multipletests

from validity_checks import group_values, BASE_PERIOD, COMPARISON_PERIODS

DATA_DIR = "data"
PERIOD_ORDER = ['normal', 'covid_2021', 'bubble']
GAME_TYPES = [2, 4]
GAME_TYPE_LABELS = {2: 'regular season', 4: 'playoffs'}

ALL_METRICS = ['FTA_DIFF', 'PF_DIFF', 'FGA_DIFF']
COMPARE_METRICS = ['FTA_DIFF', 'PF_DIFF']


def explore_data(data: pd.DataFrame, file) -> None:
    '''
    This function takes in a data frame and an output file,
    and prints dataset dimensions, missing values,
    and statistical summaries of FTA, PF, FGA, and MIN.
    '''

    print('Dataset Dimensions', file=file)
    print('Rows: ', data.shape[0], file=file)
    print('Columns: ', data.shape[1], file=file)
    print('Each row represents an NBA game.', file=file)

    print('\nMissing Values', file=file)
    print(data.isna().sum(), file=file)
    print('NICKNAME, START_POSITION, and COMMENT presents a significant'
          'amount of missing data, whileh all other columns have no'
          'missing data.', file=file)

    print('\nMissing Value Percentages', file=file)
    print(data.isna().mean() * 100, file=file)
    print('NICKNAME misses more than 90 percent of content, START_POSITION'
          'misses more than half content, and COMMENT misses all content,'
          'while other columns have no missing data.', file=file)

    columns = ['FTA', 'PF', 'FGA', 'MIN']
    print('\nStatistical Summary', file=file)
    print(data[columns].describe(), file=file)


def aggregate_team_stats(data: pd.DataFrame) -> pd.DataFrame:
    '''
    This function takes a data frame and
    aggregates players' field goal percentage (FGA),
    free throw percentage (FTA), and personal fouls (PF)
    to get their respective teams' data.
    It then returns a data frame of the team's data.
    '''

    columns = ['FTA', 'PF', 'FGA']
    data = data[data['PERIOD'] != 'exclude'].copy()
    data[columns] = data[columns].fillna(0)
    team_stats = (data.groupby(['GAME_ID', 'HOME', 'PERIOD',
                                'GAME_TYPE'])[columns].sum()
                  .reset_index())
    return team_stats


def calculate_differences(team_stats: pd.DataFrame) -> pd.DataFrame:
    '''
    This function takes in a data frame of the aggregate team data,
    and calculates the home-away difference based on FGA, FTA, and PF.
    It then returns a data frame that has the home-away differences
    of the three columns.
    '''

    home = team_stats[team_stats['HOME']].copy()
    away = team_stats[~team_stats['HOME']].copy()

    home = home.drop(columns=['HOME'])
    away = away.drop(columns=['HOME'])

    home = home.rename(columns={'FTA': 'HOME_FTA',
                                'FGA': 'HOME_FGA',
                                'PF': 'HOME_PF'})
    away = away.rename(columns={'FTA': 'AWAY_FTA',
                                'FGA': 'AWAY_FGA',
                                'PF': 'AWAY_PF'})

    games = home.merge(away, on=['GAME_ID', 'PERIOD', 'GAME_TYPE'])
    games['FTA_DIFF'] = games['HOME_FTA'] - games['AWAY_FTA']
    games['FGA_DIFF'] = games['HOME_FGA'] - games['AWAY_FGA']
    games['PF_DIFF'] = games['HOME_PF'] - games['AWAY_PF']

    return games


def formal_tests(games: pd.DataFrame) -> pd.DataFrame:
    '''
    This function uses only PERIOD == 'normal' games, separately for each
    GAME_TYPE. For FTA_DIFF, PF_DIFF, and FGA_DIFF, runs a one-sample
    t-test with null hypothesis "mean difference = 0", then applies a
    Holm correction across all tests.
    '''

    normal = games[games['PERIOD'] == BASE_PERIOD]
    rows = []
    for game_type in GAME_TYPES:
        subset = normal[normal['GAME_TYPE'] == game_type]
        for col in ALL_METRICS:
            x = subset[col].dropna()
            result = stats.ttest_1samp(x, 0)
            rows.append({
                'GAME_TYPE': GAME_TYPE_LABELS[game_type],
                'metric': col,
                'n': len(x),
                'mean_diff': x.mean(),
                't_stat': result.statistic,
                'p_value': result.pvalue,
            })
    out = pd.DataFrame(rows)
    reject, p_holm, _, _ = multipletests(out['p_value'], alpha=0.05,
                                         method='holm')
    out['p_holm'] = p_holm
    out['reject_H0'] = reject
    return out


def plot_fta_periods(games: pd.DataFrame) -> None:
    '''
    This function takes in the data frame that has the home-away difference
    and plots the FTA difference across periods.
    '''

    plt.figure(figsize=(8, 4))
    sns.barplot(data=games, x='PERIOD', y='FTA_DIFF',
                order=['normal', 'covid_2021', 'bubble'])
    plt.title('Free Throw Differences by Period')
    plt.xlabel('Period')
    plt.ylabel('Home FTA - AWAY FTA')
    plt.savefig('figures/fig7_Home_Away_FTA_Diff.png')
    plt.close()


def plot_diff_ci_periods(games: pd.DataFrame) -> None:
    '''
    This function takes in the data frame that has the home-away difference
    and plots the PF difference across periods.
    '''

    labels = ['Home FTA - Away FTA', 'Home PF - Away PF']
    titles = ['Free Throw Difference', 'Personal Foul Difference']

    fig, axs = plt.subplots(ncols=2, figsize=(12, 4))
    fig.suptitle('Mean Home-Away Differences by Period (95% CI)')

    for i in range(len(COMPARE_METRICS)):
        sns.barplot(data=games, x='PERIOD', y=COMPARE_METRICS[i],
                    order=PERIOD_ORDER, errorbar=t_ci, ax=axs[i])
        axs[i].axhline(0, linestyle='--')
        axs[i].set_title(titles[i])
        axs[i].set_xlabel('Period')
        axs[i].set_ylabel(labels[i])

    fig.savefig('figures/fig14_Home_Away_Diff_CI.png')
    plt.close(fig)


def plot_fta_distribution(games: pd.DataFrame) -> None:
    '''
    This function takes in the data frame that has the home-away difference
    and plots the FTA distribution by periods.
    '''

    periods = ['normal', 'covid_2021', 'bubble']
    fig, axs = plt.subplots(nrows=3, figsize=(8, 15))
    fig.suptitle('Distribution of Home-Away Free Throw Difference by Period',
                 fontsize=16, y=0.98)

    for i in range(len(periods)):
        subset = games[games['PERIOD'] == periods[i]]
        sns.histplot(x='FTA_DIFF', data=subset, ax=axs[i])
        axs[i].set_title(periods[i], pad=10)
        axs[i].set_xlabel('Difference in Free Throws Number (Home - Away)')
        axs[i].set_ylabel('Number of Games')

    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=3)
    fig.savefig('figures/fig8_Home_Away_FTA_Dist.png')
    plt.close(fig)


def plot_fta_histogram(games: pd.DataFrame) -> None:
    '''
    This funcion takes in a data frame of the game details containing
    home-away differences, and plots the distribution of FTA.
    '''

    plt.figure(figsize=(8, 4.5))
    sns.histplot(data=games, x='FTA_DIFF', bins=30)
    plt.title('Distribution of Free Throw Difference')
    plt.xlabel('Home FTA - Away FTA')
    plt.ylabel('Frequency')

    plt.savefig('figures/fig9_FTA_Histogram.png')
    plt.close()


def welch_tests(clean: pd.DataFrame) -> pd.DataFrame:
    """
    For each GAME_TYPE and comparison period,
    compares mean FTA_DIFF, PF_DIFF, and FGA_DIFF
    with the normal period. Returns a DataFrame with the difference in
    means, the ratio of standard deviations, the Levene (median-centered)
    p-value for equal variances, and Welch's t statistic and p-value.
    """
    rows = []
    for game_type in GAME_TYPES:
        for col in COMPARE_METRICS:
            base = group_values(clean, BASE_PERIOD, game_type, col)
            for period in COMPARISON_PERIODS:
                other = group_values(clean, period, game_type, col)
                two = stats.ttest_ind(other, base, equal_var=False)
                less = stats.ttest_ind(other, base, equal_var=False,
                                       alternative='less')
                rows.append({
                    "GAME_TYPE": GAME_TYPE_LABELS[game_type], "metric": col,
                    "period": period,
                    'n_period': len(other), 'n_normal': len(base),
                    "mean_diff": other.mean() - base.mean(),
                    "sd_ratio": other.std(ddof=1) / base.std(ddof=1),
                    "levene_p": stats.levene(other, base,
                                             center="median").pvalue,
                    "welch_t": two.statistic,
                    "welch_p": two.pvalue,
                    'p_less': less.pvalue,
                })
    out = pd.DataFrame(rows)
    out['p_less_holm'] = multipletests(out['p_less'], method='holm')[1]
    return out


def t_ci(x):
    '''
    Returns the 95% t-based confidence interval for the mean of x.
    '''
    x = pd.Series(x).dropna()
    return stats.t.interval(0.95, len(x) - 1, loc=x.mean(),
                            scale=stats.sem(x))


def main():
    os.makedirs('results', exist_ok=True)
    os.makedirs('figures', exist_ok=True)

    game_data = pd.read_csv("data/games_details_clean.csv", low_memory=False)
    team_stats = aggregate_team_stats(game_data)
    games = calculate_differences(team_stats)

    with open('results/eda_details.txt', 'w') as file:
        explore_data(game_data, file)

        print('\nTeam Statistics', file=file)
        print(team_stats.head(), file=file)

        print('\nGame Differences', file=file)
        print(games.head(), file=file)

        print('\nAverage Differences by Period', file=file)
        print(games.groupby('PERIOD')[['FTA_DIFF', 'PF_DIFF', 'FGA_DIFF']]
              .agg(['mean', 'median', 'std', 'count']), file=file)

        print('\nNormality Check', file=file)
        for period in PERIOD_ORDER:
            subset = games[games['PERIOD'] == period]
            print(period, 'FTA Histogram Sample Size: ', len(subset),
                  file=file)

        print('\nFormal Test: one-sample t-tests (normal period only, '
              'H0: mean difference = 0, Holm-corrected)', file=file)
        formal = formal_tests(games)
        print(formal.to_string(index=False), file=file)

        print('\nPeriod Comparison: Welch t-tests vs. normal period '
              '(p_less: one-sided, H0: not smaller than normal)', file=file)
        welch = welch_tests(games)
        print(welch.to_string(index=False), file=file)

    plot_fta_periods(games)
    plot_fta_distribution(games)
    plot_fta_histogram(games)
    plot_diff_ci_periods(games)


if __name__ == '__main__':
    main()
