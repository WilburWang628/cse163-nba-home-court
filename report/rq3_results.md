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

**References**

- Reade, J. J., Schreyer, D. and Singleton, C. Eliminating supportive crowds reduces referee bias. Economic Inquiry (2022), accepted version. https://ideas.repec.org/a/bla/ecinqu/v60y2022i3p1416-1436.html
