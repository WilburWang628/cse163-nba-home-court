### RQ4: Does home-court advantage differ by team?

**Short answer: the evidence that teams differ in general is weak, but Denver and Utah have a clearly larger home-court advantage than the other 28 teams.**

For each team in each normal season (2004-05 to 2018-19, plus 2021-22) we used the final standings to compute HCA = home win rate − road win rate. This gives 16 seasons for each of the 30 teams, or 480 team-seasons, with an average HCA of 0.181. Figure 5 shows each team's mean HCA.

![Figure 5](../figures/fig10_mean_hca_by_team.png)

*Figure 5. Mean home-court advantage by team over 16 normal seasons. Denver and Utah (orange) are both in the top four, and the dashed line is the league mean (0.181).*

**Do teams differ at all?** Our planned one-way ANOVA (30 groups of 16 seasons) gives F = 1.539 and p = 0.0381, so we reject the null hypothesis that all teams have the same mean HCA. But the effect is small: η² = 0.090, so the team explains only about 9% of the variation in HCA. The backup Kruskal-Wallis test gives p = 0.1548 and does not reject.

We follow the ANOVA, because Kruskal-Wallis was only our backup in case the ANOVA assumptions failed, and none of them did. Variances are similar across teams (Levene's p = 0.1718). The data look normal: 0 of 30 teams fail Shapiro-Wilk, and the test on all 480 residuals gives p = 0.1895. Seasons look independent, since the lag-1 residual correlation is −0.068, about what independence predicts (−0.067). When the data are close to normal, ANOVA has more power than Kruskal-Wallis, which only uses ranks and throws away some information. Still, we call the evidence weak. The p-value is not far below 0.05, η² is small, and most of the variation is luck: chance alone gives one season's HCA an SD of about 0.103, almost the same as the observed spread within teams (0.105).

**Denver and Utah.** The two high-altitude teams have a mean HCA of 0.240 (32 team-seasons), compared with 0.177 for the other 28 teams (448 team-seasons), a difference of +0.063. Utah ranks 1st of 30 and Denver ranks 4th. Three tests agree that this difference is significant:

- **Welch's t-test:** t = 2.467, two-sided p = 0.0189. We used Welch's version because the groups are very different in size and their variances differ (Levene's p = 0.0082).
- **Mann-Whitney U test:** p = 0.0145. It does not assume normality.
- **Team-level permutation test:** one-sided p = 0.0069. The 32 altitude seasons come from only 2 franchises, so they are not independent. This test treats each team as one observation and compares Denver + Utah with all 435 possible pairs of teams.

Figure 5 also shows that Portland (0.241) and Indiana (0.239), both at sea level, are as high as Denver (0.234). So the altitude teams stand out as a group, but a high HCA is not unique to them.

**Why might altitude matter?** Lopez, Matthews and Baumer (2017) estimated each team's home advantage with a different method, Bayesian models built on betting market data that account for team strength. They also found Denver (1st) and Utah (2nd) at the top of the NBA, and they estimated that Denver's home advantage is worth about 1.68 extra wins per season compared with a league-average team. They point out that Denver also has the largest home advantage in the NFL and MLB, and they suggest the reason is that home teams are used to the high altitude. Visiting players are not, so they may tire faster in a fast sport like basketball. The authors call this speculation and do not measure fatigue directly.

**League trend.** Figure 6 shows that the league mean HCA falls from 0.210 in 2004-05 to 0.088 in 2021-22, the lowest value in our data. This is the same decline we found in RQ1.

![Figure 6](../figures/fig12_league_hca_by_season.png)

*Figure 6. League mean HCA by season. It drifts down over time, and 2021-22 is far below every earlier season.*

**Limitations.** Each team has only 16 seasons, and one season's HCA is noisy, so the team means are not very precise. More importantly, Denver and Utah are only 2 teams, so we cannot say that altitude causes their larger HCA. Other factors could explain it, such as their arenas, their fans or their style of play, and Portland and Indiana show that a team can reach a similar HCA without altitude.

**References**

- Lopez, M. J., Matthews, G. J., & Baumer, B. S. (2017). *How often does the best team win? A unified approach to understanding randomness in North American sport.* arXiv:1701.05976 (submitted to *The Annals of Applied Statistics*). https://arxiv.org/abs/1701.05976
