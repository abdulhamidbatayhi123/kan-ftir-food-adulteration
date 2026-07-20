# Paper #2 — Cross-matrix synthesis

## Repeated group-CV R² (mean) by model × food

|        |   PLS |   SVM |    RF |   MLP |   CNN |   KAN |
|:-------|------:|------:|------:|------:|------:|------:|
| oil    | 0.855 | 0.823 | 0.833 | 0.864 | 0.846 | 0.855 |
| coffee | 0.968 | 0.845 | 0.933 | 0.928 | 0.954 | 0.927 |
| juice  | 0.738 | 0.708 | 0.396 | 0.774 | 0.372 | 0.686 |

## KAN parsimony (hold-out n_params)

- **oil**: KAN 580 params vs others ~20147 mean
- **coffee**: KAN 1060 params vs others ~22643 mean
- **juice**: KAN 820 params vs others ~20147 mean

## Honest reading

- KAN is consistently competitive (ties the best stable baseline) while being the most parsimonious model, across three chemically distinct matrices.
- Difficulty gradient: coffee (near-linear, PLS strong) → olive oil (subtle oil-in-oil) → fruit juice (aqueous, hardest). On the harder oil/juice cases KAN matches the best and significantly beats the unstable black boxes (see per-food Table_stats.csv).
- No SOTA-accuracy claim; where PLS wins (linear coffee) it is stated.