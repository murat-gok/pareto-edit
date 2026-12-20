# D6: documented single-design selection rules vs the non-dominated set

Source: `candidates_seqmodel.json` -- 150 loci, 3000 candidate designs (20-20 per locus).


All rules read these same numbers. Only the rule differs, so nothing here depends on whose outcome model is better.


## activity_first

- decided at 150/150 loci
- pick lies on the non-dominated front at 150/150 decided loci
- mean efficiency forgone vs the best available: 0.000
- mean purity forgone vs the best available: 0.502

## precision_first

- decided at 150/150 loci
- pick lies on the non-dominated front at 150/150 decided loci
- mean efficiency forgone vs the best available: 0.161
- mean purity forgone vs the best available: 0.000

## precision_gated

- decided at 66/150 loci, **abstained at 84**
- pick lies on the non-dominated front at 66/66 decided loci
- mean efficiency forgone vs the best available: 0.095
- mean purity forgone vs the best available: 0.021

## What the gate cannot do

At the gate the paper itself reports (0.90), the rule has no answer at **84/150 loci** (56%). At those loci a user following that threshold learns only that nothing qualifies. The non-dominated set still returns the achievable options and what each costs, which is the difference this paper is about.

## Gate sensitivity

| gate | abstains | decided | mean efficiency forgone |
| --- | --- | --- | --- |
| 0.50 | 27 | 123 | 0.057 |
| 0.60 | 36 | 114 | 0.062 |
| 0.70 | 48 | 102 | 0.067 |
| 0.80 | 61 | 89 | 0.070 |
| 0.90 | 84 | 66 | 0.095 |
| 0.95 | 98 | 52 | 0.138 |

The gate is a free parameter the rule gives no way to set. That is not a criticism of the threshold; it is the reason a single number cannot stand in for the trade-off.

## Before you quote these

State in the Methods that these are REIMPLEMENTATIONS of documented rules, not runs of BE-Hive: the public release predicts outcomes for a supplied sequence and exposes no recommender, so there is no tool call to make. Say that all rules were applied to one candidate set so the comparison isolates the rule. And say plainly that this is NOT an independent-model check -- that still requires BE-DICT.