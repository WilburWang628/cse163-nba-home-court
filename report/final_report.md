# Does the Crowd Win the Game? Measuring NBA Home-Court Advantage with the 2020 Bubble

## 1. Title and Authors

Wilbur Wang, Amber Yang, Zhexin Cai (CSE 163)

Code repository: https://github.com/WilburWang628/cse163-nba-home-court

## 2. Summary of Questions and Results

1. **RQ1: Is home-court advantage real, and is it shrinking?** Yes, it is real: in all 16 normal regular seasons the home team won between 57.5% and 61.2% of games, and every season is significantly above 50%. It is also shrinking, by about 2.4 percentage points per decade, but part of this decline comes from the single season 2021-22.
2. **RQ2: Did it go away without fans?** Partly. The clearest case is the bubble playoffs, where home teams won only 48.2% of games compared with 63.9% in normal playoffs, and this stays significant when we test whole playoff series instead of single games. The 2020-21 season (few or no fans) dropped to 54.35%, but 2021-22 was just as low with fans back, so we cannot separate that drop from the long-run decline.
3. **RQ3: Where does it show up in the stats?** In normal regular seasons home teams get about 1.0 more free throw attempt and 0.7 fewer fouls per game than their opponents, but the same number of shots. These gaps were smaller without fans, but none of the drops is significant after the Holm correction.
4. **RQ4: Does it differ by team?** Only a little. Denver and Utah, the two high-altitude teams, have a mean home-minus-road win rate of 0.240 compared with 0.177 for the other 28 teams, which is significant, but Portland and Indiana are just as high, so altitude can only be part of the story.

## 3. Motivation

Everyone says home teams have an advantage, but nobody really knows why. It could be the fans, not having to travel, or being used to your own court. In a normal season all of these happen at the same time, so it is hard to tell them apart.

2020 gives us a way to separate them. In the Orlando bubble (July 30 to October 11, 2020) there were no fans and no travel, and every team played on the same neutral courts. In the 2020-21 season teams were traveling again but mostly playing in empty or almost empty arenas. Comparing these periods with normal seasons shows how much of the advantage is left when the crowd is gone. The free throw and foul numbers also let us check whether crowds might affect the referees.

This matters outside of being interesting. Sports betting models and team analytics usually add a fixed amount for home-court advantage to their predictions. If the advantage is smaller than people think, or is shrinking over time, those predictions could be off.

## 4. Dataset

We use the Kaggle dataset **NBA games data** by Nathan Lauga (https://www.kaggle.com/datasets/nathanlauga/nba-games). It covers every NBA game from the 2003-04 season to December 2022 and was collected from stats.nba.com. We use four of its five CSV files (we do not use `players.csv`):

- `games.csv`: one row per game, with the date, season, home and away team IDs, points, shooting percentages, assists, rebounds and `HOME_TEAM_WINS`. This is our main file for RQ1 and RQ2.
- `games_details.csv`: one row per player per game, including free throw attempts (`FTA`), personal fouls (`PF`), field goal attempts (`FGA`) and minutes (`MIN`). We use it for RQ3.
- `ranking.csv`: every team's standings for every day of the season, including home and road records as text like "30-11". We use it for RQ4.
- `teams.csv`: matches each `TEAM_ID` to the team's city and nickname, so we can show team names.

To download: sign in to Kaggle, open the link above, click **Download**, and unzip `archive.zip` into a `data/` folder in the project. The README in our repository lists the exact commands and the order to run the scripts in.

## 5. Method

All of our code is in Python with pandas, SciPy, statsmodels and matplotlib. Each script writes its numbers to a text file in `results/` and its plots to `figures/`, and every number in this report comes from those files.

**Cleaning (`clean.py`).** We drop games with missing scores or repeated `GAME_ID`s, keep only regular-season and playoff games, and add `GAME_TYPE`, `POINT_DIFF` (home points minus away points), `BUBBLE` and `PERIOD` (Section 6). We also clean the other three files, for example splitting the "30-11" home and road records in `ranking.csv` into numbers.

**EDA (`eda_games.py`).** We summarize the data size, missing values and research variables, and make tables and plots of the home win rate by season and by period.

**RQ1 (`validity_checks.py`, `robustness_checks.py`).** For each normal regular season we run an exact binomial test of whether the home win rate equals 50%, with a Bonferroni correction for the 16 tests. Then we fit an OLS regression of the season home win rate on `SEASON` to test for a trend, check its assumptions, and look at Cook's distance for influential seasons. Because the OLS uses only 16 averages, we also fit a logistic regression with one row per game.

**RQ2 (`validity_checks.py`, `robustness_checks.py`).** We compare the `covid_2021` and `bubble` periods with the normal period, keeping regular season and playoffs separate. For the home win rate we use two-proportion z-tests, and for `POINT_DIFF` we use Welch's t-tests. We back both up with permutation tests (10,000 shuffles), then add a series-level permutation test for playoffs, a Holm correction across the comparisons, and a power analysis. Finally we compare 2020-21 with its neighbouring seasons and with logistic trend predictions.

**RQ3 (`eda_details.py`).** We add up `FTA`, `PF` and `FGA` by game and team, and compute home minus away for each game. We use one-sample t-tests in the normal period to check whether each gap is different from 0, and one-sided Welch's t-tests to check whether the gaps shrink in the no-fan periods, with a Holm correction.

**RQ4 (`eda_ranking.py`).** We take each team's final standings for each normal season and compute its home-court advantage, HCA = home win rate minus road win rate. We use a one-way ANOVA to test whether the 30 teams differ, and Welch's t-test plus a team-level permutation test to compare Denver and Utah with the other teams.

## 6. Exploratory Data Analysis

**Cleaning.** The raw `games.csv` has 26,651 rows. After cleaning we keep 24,835 regular-season and playoff games from 2003-10-28 to 2022-12-22. Cleaning removed rows with missing scores, repeated `GAME_ID`s, preseason games and play-in games.

**Missing values.** In the raw `games.csv`, 99 rows (0.37%) are missing every box-score column for both teams. All 99 are preseason games from October 2003 that are marked "Final", so they are finished games whose box scores were never recorded. Dropping them loses no regular-season or playoff game, and the cleaned data has no missing values. In the other files, the columns with missing values are ones we do not use: `NICKNAME`, `START_POSITION` and `COMMENT` in `games_details.csv`, `RETURNTOPLAY` in `ranking.csv` (98.1% missing; it only exists for the 2019-20 restart), and `ARENACAPACITY` in `teams.csv` (4 of 30 teams).

**PERIOD labels.** Every game gets one of four labels:

| PERIOD | Games | Why |
|---|---|---|
| normal | Seasons 2004-05 to 2018-19, and 2021-22 | Regular crowds; the comparison group |
| covid_2021 | The 2020-21 season | Very few or no fans in most arenas |
| bubble | Played from 2020-07-30 to 2020-10-11 | Orlando bubble: no fans, neutral site |
| exclude | 2003-04, 2022-23, and non-bubble 2019-20 games | 2022-23 is incomplete; the others are left out by design |

This gives 19,439 normal regular-season games and 1,341 normal playoff games, 1,080 and 85 games in 2020-21, and 88 and 83 games in the bubble. Over all 24,835 games the home team won 59.1% of the time, and the mean `POINT_DIFF` was +2.87 points.

**What we found that changed our analysis.** Our EDA and assumption checks turned up three problems, and each one changed what we did next:

- **2021-22 is a very influential point.** The 2021-22 season, with fans back, had a home win rate of only 54.4%, far below every earlier normal season. In the OLS trend its Cook's distance is 1.213, almost five times the usual cutoff of 4/n = 0.25. So we report every trend result with and without 2021-22, and we added the RQ2 check that compares 2020-21 with its neighbouring seasons.
- **Playoff games are not independent.** Playoff games come in series of 4 to 7 games between the same two teams. The 83 bubble playoff games come from only 15 series, so treating them as 83 independent games could make p-values too small. We added a permutation test that shuffles whole series.
- **The bubble sample is small.** The bubble has only 88 regular-season and 83 playoff games. Large-sample tests may not be reliable at that size, and a non-significant result might just mean we did not have enough games. We added permutation tests, which do not need a large sample, and a power analysis.

We also checked whether games in a season depend on each other by computing the lag-1 autocorrelation of `HOME_TEAM_WINS` in date order. 15 of the 16 seasons are inside the 95% bound, which is about what chance alone would give.

## 7. Results

### RQ1: Is home-court advantage real, and is it shrinking?

**It is real.** Figure 1 shows the home win rate for each normal regular season. It is above 50% every year, between 57.5% (2014-15) and 61.2% (2012-13), with 54.4% in 2021-22. An exact binomial test rejects a 50% win rate in all 16 seasons. The largest p-value is for 2021-22 (p = 0.0023), and it is still significant after a Bonferroni correction for 16 tests (p = 0.036). The smallest expected count under the null is 495 games, so sample size is not a concern.

![Figure 1](../figures/fig1_home_win_rate_by_season.png) ![Figure 2](../figures/fig6_rq1_logistic_trend.png)

*Figure 1 (left). Home win rate by season, normal regular-season games: every season is well above 50%, and 2021-22 (the last point) is much lower than the rest. Figure 2 (right). Logistic regression trend, with and without 2021-22: without the last season the line is flatter.*

**It is shrinking.** An OLS regression of the season home win rate on `SEASON` gives a slope of -0.00241 per season, which is -2.41 percentage points per decade (p = 0.0016, R² = 0.522). The OLS assumptions look fine: the residuals are close to normal (Shapiro-Wilk p = 0.99), there is no autocorrelation (Durbin-Watson = 2.40), and adding a squared term does not help (p = 0.081).

Because the OLS treats 16 season averages equally (including the short 2011-12 season with only 990 games), we also fit a logistic regression with one row per game (n = 19,439). It gives the same answer: the log-odds of a home win go down by 0.00999 per season (p = 0.00087), an odds ratio of 0.905 per decade. The predicted home win rate falls from 60.9% in 2004-05 to 56.8% in 2021-22 (Figure 2). A likelihood-ratio test of a straight line against a separate effect for each season gives p = 0.76, so a straight line fits well.

**But part of the decline comes from 2021-22.** As we found in the EDA, 2021-22 has a Cook's distance of 1.213 in the OLS, well above the cutoff of 0.25. When we drop it, the OLS slope shrinks to -0.00156 per season (p = 0.017). In the logistic model the slope shrinks to -0.00647 and is no longer significant (p = 0.062). So the downward trend is real across all normal seasons, but about a third of the OLS slope depends on one unusual season, and the trend before COVID is weaker.

### RQ2: Did home-court advantage go away without fans?

Figure 3 shows the home win rate in each period. Our answer is "partly", and the strength of the evidence is very different across the four comparisons.

![Figure 3](../figures/fig2_home_win_rate_by_period.png)

*Figure 3. Home win rate by period, regular season and playoffs, with 95% confidence intervals. The bubble playoffs are the only group below 50%.*

**The strongest evidence: the bubble playoffs.** In the bubble playoffs home teams won only 48.2% of games (40 of 83), compared with 63.9% in normal playoffs. The two-proportion z-test gives p = 0.0040, and the permutation test gives p = 0.0074. The mean `POINT_DIFF` also fell from +4.5 to +1.0 points (Welch p = 0.032).

The obvious worry is that playoff games are not independent, so we shuffled whole series instead of single games. The series-level permutation test gives p = 0.0046 for the win rate and p = 0.019 for `POINT_DIFF`, almost the same as the game-level tests. The reason is that home court switches between the two teams in a series, so the stronger team's edge shows up as home wins in some games and home losses in others. The win rate result also survives a Holm correction across the four win-rate comparisons (p = 0.012), but the `POINT_DIFF` result does not (Holm p = 0.096). In the bubble "home" only meant which team was listed as home, since every game was in the same arenas with no fans, so a win rate near 50% is what we would expect if the crowd and travel are what create the advantage.

**2020-21: a real drop, but not clearly caused by the missing fans.** In the 2020-21 regular season the home win rate was 54.35%, compared with 59.05% in all normal regular seasons (z-test p = 0.0023, Holm p = 0.0090), and the mean `POINT_DIFF` fell from +2.84 to +0.94 (Welch p = 0.000061). With 1,080 games this test had about 86% power, so the drop is not just luck. It is also lower than the season before COVID: 54.35% against 59.27% in 2018-19 (p = 0.017). And it is lower than a logistic trend fit only on 2004-05 to 2018-19, which predicts 57.96% (exact binomial test, p = 0.018).

The problem is the season after. In 2021-22 the fans were back, but the home win rate was 54.39%, basically the same as 2020-21's 54.35% (p = 0.985). When the trend includes all normal seasons, so 2021-22 is in the fit, it predicts 57.02% for 2020-21, and the gap is no longer significant (p = 0.080). Figure 4 shows this: 2020-21 sits right next to 2021-22, both below the trend lines. So we cannot tell whether 2020-21 was low because there were no fans, or because home-court advantage was already falling and kept falling.

![Figure 4](../figures/fig15_rq2_covid_vs_trend.png)

*Figure 4. The 2020-21 home win rate compared with the two logistic trend lines. 2020-21 is below both lines but at the same level as 2021-22, when fans were back.*

**The other two groups: no evidence, not "no difference".** The bubble regular season (55.7%, 88 games) and the 2020-21 playoffs (56.5%, 85 games) are both lower than normal, but neither is significant (z-test p = 0.52 and p = 0.17). These groups are too small to tell. For the bubble regular season the power to detect a gap as large as the one we saw is only about 10%, the smallest gap we could detect with 80% power is 14.9 percentage points, and we would need about 1,851 games instead of 88. So we can only say there is no evidence of a difference, not that there is no difference.

**Limitations of the 2020-21 checks.** These checks compare one season with a few others, so they cannot separate the effect of missing fans from other things that changed in 2020-21, such as its shortened 72-game schedule. The binomial test against a trend prediction treats the predicted rate as exact, so its p-value is somewhat too small. And as above, a result that is not significant means no evidence of a difference, not evidence of no difference.

### RQ3: Where does home-court advantage show up in the stats?

**Short answer: In normal seasons home teams get more free throw attempts and commit fewer fouls than their opponents, but they take the same number of shots; in no-fan periods both gaps are smaller, but we only have weak evidence of this, and none of the drops is significant after correction.**

**Normal seasons.** For each game we computed home minus away for free throw attempts (FTA), personal fouls (PF) and field goal attempts (FGA), and tested whether the mean is 0 with one-sample t-tests (normal period only, Holm-corrected across six tests). In regular seasons (n = 19,439 games), home teams attempted 1.01 more free throws per game (t = 14.91, Holm p = 2.79e-49) and committed 0.69 fewer fouls (t = -18.66, Holm p = 2.71e-76). The difference in field goal attempts was only 0.04 (t = 0.56, Holm p = 0.57), so we have no evidence that home teams take more shots. The playoffs (n = 1,341 games) show the same pattern with bigger gaps: 2.21 more free throws (t = 8.68, Holm p = 3.27e-17), 1.29 fewer fouls (t = -9.76, Holm p = 3.59e-21), and again no significant difference in shots (0.31, t = 1.26, Holm p = 0.41).

**Without fans.** We compared 2020-21 and the bubble with the normal period using one-sided Welch t-tests, where the alternative is that the home-away gap is smaller. We report the one-sided p-value (p_shrink) and the Holm-corrected one. All eight gaps moved toward zero, but the evidence is weak:

| Game type | Period (n) | Metric | Change in gap | t | p_shrink | Holm p |
|---|---|---|---|---|---|---|
| Regular season | 2020-21 (1,080) | FTA | -0.22 | -0.79 | 0.216 | 0.592 |
| Regular season | 2020-21 (1,080) | PF | +0.36 | 2.35 | 0.0095 | 0.076 |
| Regular season | Bubble (88) | FTA | -0.99 | -0.92 | 0.181 | 0.592 |
| Regular season | Bubble (88) | PF | +0.15 | 0.26 | 0.397 | 0.592 |
| Playoffs | 2020-21 (85) | FTA | -1.57 | -1.62 | 0.054 | 0.379 |
| Playoffs | 2020-21 (85) | PF | +0.67 | 1.31 | 0.097 | 0.483 |
| Playoffs | Bubble (83) | FTA | -1.11 | -1.05 | 0.148 | 0.592 |
| Playoffs | Bubble (83) | PF | +0.82 | 1.51 | 0.067 | 0.402 |

For FTA a negative change means a smaller gap; for PF a positive change means a smaller gap, because home teams normally commit fewer fouls. Only one test is significant before correction: the 2020-21 regular-season foul gap (p_shrink = 0.0095). After Holm correction it is not significant (p = 0.076), and the other seven are not significant either way. Figure 5 shows this for all games in each period: the free throw gap is about 1.09 in normal seasons, 0.79 in 2020-21 and 0.54 in the bubble, and the bubble confidence intervals are very wide and include 0 in both panels. The bubble groups have only 83 to 88 games, so the tests have little power. We therefore have no evidence that the gaps shrank, which is not the same as evidence that they did not change.

![Figure 5](../figures/fig14_Home_Away_Diff_CI.png)

*Figure 5. The home-away free throw and foul gaps are clearly away from 0 in normal seasons, and they are smaller in 2020-21 and the bubble, but the no-fan confidence intervals are wide.*

**Interpretation.** Free throws and fouls are decided by referees' calls, while shot attempts mostly depend on how the teams play. Home teams do not take more shots (FGA), yet they get more free throws and fewer fouls called against them. So part of home-court advantage may show up through referee decisions. But players also affect how many fouls they draw and commit, and we cannot see individual calls. The no-fan results point in the same direction: every gap moved toward zero, which is what we would expect if a crowd pushes referees toward the home team. But only the 2020-21 regular-season foul gap came close to significance, and it did not survive the Holm correction. Studies of soccer found that referees favor the home team less in empty stadiums (Reade, Schreyer and Singleton, 2022). Our NBA results fit that idea, but they are correlational and cannot show that crowds cause the differences. The no-fan periods also changed other things, such as the shortened schedule and, in the bubble, a neutral site.

**Limitations.** Games are not fully independent. The same teams appear in many games, and playoff games come in series between the same two teams. This means our p-values may be too small, especially the borderline ones. Some player data are also missing: NICKNAME is missing in 92.3% of rows, START_POSITION in 51.8% and COMMENT in 100%. We do not use these columns, and FTA, PF and FGA have no missing values. But our team totals are sums of player rows, so any player rows missing from the source would make the totals slightly off, and we could not check this.

### RQ4: Does home-court advantage differ by team?

**Short answer: the evidence that teams differ in general is weak, but Denver and Utah have a clearly larger home-court advantage than the other 28 teams.**

For each team in each normal season (2004-05 to 2018-19, plus 2021-22) we used the final standings to compute HCA = home win rate − road win rate. This gives 16 seasons for each of the 30 teams, or 480 team-seasons, with an average HCA of 0.181. Figure 6 shows each team's mean HCA.

![Figure 6](../figures/fig10_mean_hca_by_team.png)

*Figure 6. Mean home-court advantage by team over 16 normal seasons. Denver and Utah (orange) are both in the top four, and the dashed line is the league mean (0.181).*

**Do teams differ at all?** Our planned one-way ANOVA (30 groups of 16 seasons) gives F = 1.539 and p = 0.0381, so we reject the null hypothesis that all teams have the same mean HCA. But the effect is small: η² = 0.090, so the team explains only about 9% of the variation in HCA. The backup Kruskal-Wallis test gives p = 0.1548 and does not reject.

We follow the ANOVA, because Kruskal-Wallis was only our backup in case the ANOVA assumptions failed, and none of them did. Variances are similar across teams (Levene's p = 0.1718). The data look normal: 0 of 30 teams fail Shapiro-Wilk, and the test on all 480 residuals gives p = 0.1895. Seasons look independent, since the lag-1 residual correlation is −0.068, about what independence predicts (−0.067). When the data are close to normal, ANOVA has more power than Kruskal-Wallis, which only uses ranks and throws away some information. Still, we call the evidence weak. The p-value is not far below 0.05, η² is small, and most of the variation is luck: chance alone gives one season's HCA an SD of about 0.103, almost the same as the observed spread within teams (0.105).

**Denver and Utah.** The two high-altitude teams have a mean HCA of 0.240 (32 team-seasons), compared with 0.177 for the other 28 teams (448 team-seasons), a difference of +0.063. Utah ranks 1st of 30 and Denver ranks 4th. Three tests agree that this difference is significant:

- **Welch's t-test:** t = 2.467, two-sided p = 0.0189. We used Welch's version because the groups are very different in size and their variances differ (Levene's p = 0.0082).
- **Mann-Whitney U test:** p = 0.0145. It does not assume normality.
- **Team-level permutation test:** one-sided p = 0.0069. The 32 altitude seasons come from only 2 franchises, so they are not independent. This test treats each team as one observation and compares Denver + Utah with all 435 possible pairs of teams.

Figure 6 also shows that Portland (0.241) and Indiana (0.239), both at sea level, are as high as Denver (0.234). So the altitude teams stand out as a group, but a high HCA is not unique to them.

**Why might altitude matter?** Lopez, Matthews and Baumer (2017) estimated each team's home advantage with a different method, Bayesian models built on betting market data that account for team strength. They also found Denver (1st) and Utah (2nd) at the top of the NBA, and they estimated that Denver's home advantage is worth about 1.68 extra wins per season compared with a league-average team. They point out that Denver also has the largest home advantage in the NFL and MLB, and they suggest the reason is that home teams are used to the high altitude. Visiting players are not, so they may tire faster in a fast sport like basketball. The authors call this speculation and do not measure fatigue directly.

**League trend.** Figure 7 shows that the league mean HCA falls from 0.210 in 2004-05 to 0.088 in 2021-22, the lowest value in our data. This is the same decline we found in RQ1.

![Figure 7](../figures/fig12_league_hca_by_season.png)

*Figure 7. League mean HCA by season. It drifts down over time, and 2021-22 is far below every earlier season.*

**Limitations.** Each team has only 16 seasons, and one season's HCA is noisy, so the team means are not very precise. More importantly, Denver and Utah are only 2 teams, so we cannot say that altitude causes their larger HCA. Other factors could explain it, such as their arenas, their fans or their style of play, and Portland and Indiana show that a team can reach a similar HCA without altitude.

## 8. Impact and Limitations

**Who benefits.** Several groups could use our results. Sportsbooks and betting models usually add a fixed amount for the home team. Our results suggest that amount should not stay the same: the home win rate in normal seasons fell by about 2.4 percentage points per decade, and the playoff bubble showed that the edge can disappear when conditions change. Team analytics departments and the people who make the league schedule can use the team-level results (RQ4), for example when planning road trips to Denver and Utah. Researchers who study referee bias can use our RQ3 numbers as a starting point. In normal regular seasons, home teams got about 1.0 more free throw attempt and committed about 0.7 fewer fouls per game than visitors, while the number of shots was about the same.

**Possible harms and misuse.** Our results could be misused in a few ways:

- **Betting on the trend.** Someone could treat "home-court advantage is falling" as a betting rule. Part of the decline comes from the single 2021-22 season. Without it, the game-level trend is no longer significant (p = 0.062).
- **Concluding that fans do not matter.** Someone could point to the bubble regular season, where the home win rate (55.7%) was not significantly different from normal, and say crowds have no effect. That sample was only 88 games, so the test had very little power. A result that is not significant means "no evidence", not "no effect". The bubble playoffs actually show the opposite: home teams won only 48.2% of games, compared with 63.9% in normal playoffs.
- **Labeling referees as biased.** The home team gets more free throws and fewer fouls, but this does not prove that referees favor the home team. Home teams may also play more aggressively, or simply be the stronger team that night. Our data cannot tell these apart, so calling referees biased based on our results would be unfair.

**Biases and limitations in our data.** The data and the analysis have several limitations:

- **Small bubble samples.** The bubble had only 88 regular-season and 83 playoff games. For the bubble regular season, the chance of detecting a gap as large as the one we saw was only about 10%, and we would have needed about 1,851 games instead of 88.
- **2020-21 is mixed up with the long-run decline.** The 2020-21 home win rate (54.35%) was lower than normal, but 2021-22, when fans were back, was almost exactly the same (54.39%, p = 0.985). So we cannot tell whether the 2020-21 drop came from missing fans or from the long-run decline. The 2020-21 season was also shortened to 72 games.
- **Games are not fully independent.** Games played by the same team share its players, coaching and injuries. Playoff games come in series of 4 to 7 games between the same two teams. We checked this with a series-level permutation test for the playoffs, but our other p-values may still be somewhat too small.
- **Limited coverage.** The data ends in December 2022, so the 2022-23 season is incomplete and we left it out. We also studied only the NBA.
- **"Home" in the bubble is only a label.** In the bubble, every game was played on the same neutral courts in Orlando, so the "home" team was just the team the league listed as home. It is not a normal home game without fans.

**How to use (and not use) our results.** Our results describe NBA games from the 2003-04 season to 2022. They are most useful for understanding the size and trend of the NBA home edge in that period. They should not be used for:

- **Other sports or leagues.** Football, hockey, soccer and college basketball have different schedules, rules and crowds, so their home advantage can be very different.
- **Partial crowds.** We only compared full crowds, empty arenas and the neutral bubble. We cannot say what happens with half-full arenas, or how home advantage changes with crowd size.
- **Single games or teams.** We tested averages over hundreds of games. A 59% home win rate does not mean a given home team has a 59% chance tonight, since team strength matters much more.
- **Causes.** Our results do not show what causes home-court advantage. Fans, travel, familiarity with the arena, referees and altitude all change together, and even the 2020 seasons changed several of them at once.

## 9. Challenge Goals

**New Library.** We learned and used two libraries that we did not cover in CSE 163. From SciPy (`scipy.stats`) we used `binomtest`, `ttest_ind` (Welch's version), `permutation_test`, `shapiro`, `levene`, `f_oneway`, `kruskal` and `mannwhitneyu`. From statsmodels we used `OLS` and the formula version of `logit` for the trends, `proportions_ztest` for comparing win rates, `durbin_watson` for checking residuals, `multipletests` for the Holm and Bonferroni corrections, and `NormalIndPower` for the power analysis. In the proposal we planned to use these libraries for all four questions, and we did.

**Result Validity.** In the proposal we planned to back up each main result with a test: binomial tests and a slope test for RQ1, a z-test, t-test and permutation test for RQ2, paired tests with a Holm correction for RQ3, and an ANOVA for RQ4. We did all of these, and went further in three ways. First, for every planned test we checked its assumptions and wrote the results to `results/` (normality, equal variances, independence, linearity and influential points). Second, when a check failed, we added a fix instead of just reporting the problem: a logistic regression and a with/without-2021-22 comparison for the influential season, a series-level permutation test for dependent playoff games, a team-level permutation test for RQ4 (because Denver and Utah's 32 seasons come from only 2 teams), and rank-based backup tests (Kruskal-Wallis and Mann-Whitney). Third, we added a Holm correction across the RQ2 comparisons, a power analysis so we could tell "no evidence" apart from "no difference", and the check of 2020-21 against its neighbouring seasons and the trend.

## 10. Work Plan Evaluation

In the proposal we planned the work like this:

| Task | Who | Planned time |
|---|---|---|
| 1. Data cleaning | Wilbur | ~5 hrs |
| 2. RQ1 | Wilbur | ~4 hrs |
| 3. RQ2 | Amber | ~6 hrs |
| 4. RQ3 | Zhexin | ~8 hrs |
| 5. RQ4 | Amber | ~4 hrs |
| 6. Testing, report and slides | Everyone | ~3 hrs each |

The biggest difference from the plan was how the work was split over time. During the EDA stage Wilbur took on more of the work than planned. For the final stage we rebalanced it: Zhexin wrote the RQ3 results, and Amber wrote the RQ4 results and the impact and limitations section. The part that grew the most compared with the plan was Result Validity. Each assumption check that failed led to a new test (for example the logistic trend, the series-level permutation test and the power analysis), so the analysis ended up much larger than the tests listed in our proposal. Because of this, our estimates for the analysis tasks (especially RQ1 and RQ2) were too low: we planned time for running each test once, not for checking its assumptions and adding a new test when a check failed. Our estimates for cleaning were closer, because the cleaning steps were the same as in the proposal.

## 11. Testing

We have six test files with 62 test functions in total, and all of them pass. Each test builds a small hand-made DataFrame (usually 2 to 10 rows) whose correct answer we can work out by hand, runs one of our functions on it, and checks the result with `assert`. None of the tests use the real data, so they run quickly and the expected values do not depend on the Kaggle files.

- `test_clean.py` (10 tests): loading the CSVs, dropping missing and repeated games, `GAME_TYPE`, `POINT_DIFF`, the `PERIOD` and `BUBBLE` labels (including games on the first and last bubble day), splitting "30-11" records, converting minutes, and the `HOME` flag for players.
- `test_eda.py` (5 tests): the missing-value table, numeric summaries, and home win rates by season and by period.
- `test_validity_checks.py` (13 tests): binomial tests, lag-1 autocorrelation, the OLS trend and its checks, z-tests, Welch's t-tests and permutation tests.
- `test_robustness_checks.py` (17 tests): the logistic trend, series IDs and series-level permutation tests, Holm and Bonferroni corrections, power and sample-size calculations, and the 2020-21 checks.
- `test_eda_ranking.py` (11 tests): final standings, HCA, unusual game counts, merging team names, team residuals, eta squared, and the team-pair permutation test.
- `eda_details_test.py` (6 tests): adding up player stats by team, home-minus-away differences, the one-sample and Welch tests, confidence intervals, and the direction of the one-sided `p_shrink` test.

We trust these tests because the expected values are worked out by hand, not copied from the function's output, and because the test data includes edge cases on purpose, such as repeated rows, missing values and games right on the bubble boundaries. For example, a game dated 2020-07-30 must be labeled `bubble` and one dated 2020-10-12 must not, and a 2020-21 season with 1 home win in 4 games against a 2018-19 season with 3 in 4 must give z = -√2. We added `test_shrink_direction` after we found that the one-sided test for fouls was pointing the wrong way (home teams commit fewer fouls, so "shrinking" means getting larger), so this bug cannot come back without a test failing.

We also run `flake8` on every script, and it reports no problems.

## 12. Citations and Collaboration

**Data**

- Lauga, N. *NBA games data*. Kaggle. https://www.kaggle.com/datasets/nathanlauga/nba-games

**Libraries (official documentation)**

- pandas development team. *pandas documentation*. https://pandas.pydata.org/docs/
- SciPy developers. *SciPy documentation: Statistical functions (scipy.stats)*. https://docs.scipy.org/doc/scipy/reference/stats.html
- statsmodels developers. *statsmodels documentation*. https://www.statsmodels.org/stable/
- Matplotlib development team. *Matplotlib documentation*. https://matplotlib.org/stable/
- seaborn developers. *seaborn documentation*. https://seaborn.pydata.org/
- python-pptx developers. *python-pptx documentation*. https://python-pptx.readthedocs.io/
- python-docx developers. *python-docx documentation*. https://python-docx.readthedocs.io/

**Other sources**

- Reade, J. J., Schreyer, D., & Singleton, C. (2022). *Eliminating supportive crowds reduces referee bias.* Economic Inquiry, 60(3), 1416-1436. https://ideas.repec.org/a/bla/ecinqu/v60y2022i3p1416-1436.html
- Lopez, M. J., Matthews, G. J., & Baumer, B. S. (2017). *How often does the best team win? A unified approach to understanding randomness in North American sport.* arXiv:1701.05976 (submitted to *The Annals of Applied Statistics*). https://arxiv.org/abs/1701.05976

**Collaboration.** We used Claude Code, an AI coding assistant, in three ways. We used it to help debug our code when we got errors or wrong results. When we did not know how to write something, we asked it to explain the idea and how the library works. We also used it to help draft a first version of this report, which we then checked and edited. The research questions and the methods were our own, from our proposal. We checked the results ourselves using our tests on small hand-made data, and every number in this report comes from the output files our scripts write to `results/`.

## Appendix: Other Figures

These figures are produced by our scripts but are not discussed in the main text.

![Figure A1](../figures/fig3_point_diff_by_period.png)

*Figure A1. Distribution of `POINT_DIFF` (home points minus away points) in each period.*

![Figure A2](../figures/fig4_rq1_trend_diagnostics.png)

*Figure A2. Residual diagnostics for the RQ1 OLS trend: Q-Q plot and residuals against season.*

![Figure A3](../figures/fig5_rq2_point_diff_qq.png)

*Figure A3. Q-Q plots of `POINT_DIFF` for each period and game type, used to check the normality assumption of the RQ2 Welch's t-tests.*

![Figure A4](../figures/fig16_presentation_win_rates.png)

*Figure A4. Simplified home win rate chart made for our class presentation.*

![Figure A5](../figures/fig11_hca_boxplot_by_team.png)

*Figure A5. Spread of season HCA for each team over 16 normal seasons.*

![Figure A6](../figures/fig13_hca_residual_qq.png)

*Figure A6. Q-Q plot of the 480 HCA residuals (HCA minus team mean), used to check the normality assumption of the RQ4 ANOVA.*

![Figure A7](../figures/fig7_Home_Away_FTA_Diff.png)

*Figure A7. Mean home-minus-away free throw attempts by period, with 95% confidence intervals.*

![Figure A8](../figures/fig8_Home_Away_FTA_Dist.png)

*Figure A8. Distribution of the home-minus-away free throw difference in each period.*

![Figure A9](../figures/fig9_FTA_Histogram.png)

*Figure A9. Distribution of the home-minus-away free throw difference over all games.*
