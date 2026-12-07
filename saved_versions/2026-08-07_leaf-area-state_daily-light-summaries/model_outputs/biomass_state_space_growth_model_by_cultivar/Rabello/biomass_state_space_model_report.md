# Leaf-area-state light-to-growth model

This is the recommended replacement model. It uses visible leaf area and
cumulative DLI as states. Dry mass and fresh/wet mass are terminal outputs
estimated from leaf area; dry mass is not propagated as a state.

The previous Gompertz curve model was useful for drawing smooth non-decreasing
growth curves, but it was too endpoint-conditioned for a main mechanistic claim:
each group's final leaf-area endpoint acted as a carrying-capacity
term. That lets the daily curve inherit information from the final outcome. The
model below removes that shortcut. It simulates leaf area directly from daily
light inputs and then predicts terminal dry/fresh mass from final leaf area
using output equations.

```text
x[g,k] = [L[g,k], C[g,k]]^T
u[g,k] = [D[g,k], Pbar[g,k], Pmax[g,k], qcap[g,k]]^T
C[g,k+1] = C[g,k] + D[g,k]
I[g,k] = 1 - exp(-k_ext * L[g,k] / A_pot)
L[g,k+1] = L[g,k] + G[g,k] * f_D(D[g,k]) * f_L(L[g,k])
y_D[g,K] = h_D(L[g,K], cultivar, replicate)
y_F[g,K] = h_F(L[g,K], cultivar, replicate)
```

Where:

- `L[g,k]` is mean visible leaf area per plant at day `k` for group `g` (cm2).
- `C[g,k]` is cumulative DLI (mol m-2).
- `D[g,k]` is the measured daily DLI input.
- `Pbar[g,k]`, `Pmax[g,k]`, and `qcap[g,k]` are mean PPFD, maximum PPFD, and
  fraction of time at the PPFD cap.
- `I[g,k]` is the Beer-Lambert intercepted-light fraction.
- `G[g,k]` is a positive nonlinear leaf-area gain term in cm2 day-1, driven by
  cultivar, replicate, plant age, DLI, cumulative DLI, PPFD, cap fraction, and
  current canopy size.
- `f_D(.)` is a bounded daily-DLI response and `f_L(.)` is a canopy-size
  multiplier that allows small plants and large plants to respond differently.
- `h_D(.)` and `h_F(.)` are terminal dry-mass and fresh/wet-mass output
  equations from final leaf area.

This is not a linear one-step model. The update is recursive, nonlinear, and
input driven: today's leaf-area state changes tomorrow's canopy size, which
changes the next day's light interception and growth increment.

It is fitted to the biomass-linked daily leaf-area target and terminal dry/fresh
mass. The daily target preserves the raw image values for audit, but treats
destructive dry and fresh mass as trusted endpoint information. The model still
does not use final leaf area as a group-specific carrying capacity inside the
state equation.

## Open-loop all-data simulation

- Daily biomass-linked leaf-area target after emergence: R2 = 0.982, RMSE = 5.15 cm2, MAE = 3.85 cm2.
- Terminal dry mass: R2 = 0.892, RMSE = 0.22 g, MAE = 0.15 g.
- Terminal fresh mass: R2 = 0.892, RMSE = 5.11 g, MAE = 4.02 g.

These values are lower than the endpoint-conditioned Gompertz fit by design.
They are more credible than the earlier endpoint-conditioned curve because the
model is being asked to match a daily calibrated growth target and destructive
harvest mass without using final leaf area as a fitted carrying-capacity term.

## Observer-filtered all-data state estimate

- Daily biomass-linked leaf-area target after emergence: R2 = 0.998, RMSE = 1.64 cm2, MAE = 1.04 cm2.
- Terminal dry mass: R2 = 0.928, RMSE = 0.18 g, MAE = 0.14 g.
- Terminal fresh mass: R2 = 0.936, RMSE = 3.96 g, MAE = 2.94 g.

The observer-filtered state estimate uses the same trained growth equation, but
updates the leaf-area state whenever a real camera observation is available.
This is the appropriate operating mode for the greenhouse system because images
are available during the crop cycle.

## Leave-one-experimental-trajectory-out validation

- Open-loop daily leaf area: R2 = 0.934, RMSE = 9.79 cm2, MAE = 6.71 cm2.
- Open-loop terminal dry mass: R2 = 0.356, RMSE = 0.53 g, MAE = 0.39 g.

The primary grouped validation holds out one complete replicate--treatment--
cultivar trajectory at a time and trains on the remaining trajectories. This is
the most useful validation for the current dataset because it uses the 12
treatment-by-replicate experimental units per cultivar, while still preventing
daily rows from the held-out trajectory from leaking into training.

## Observer-filtered leave-one-experimental-trajectory-out validation

- Observer daily leaf area: R2 = 0.998, RMSE = 1.83 cm2, MAE = 1.09 cm2.
- Observer terminal dry mass: R2 = 0.928, RMSE = 0.18 g, MAE = 0.15 g.

This is the stronger validation result for a camera-equipped greenhouse. It
tests whether the model can track a held-out experimental trajectory when it
receives the same kind of daily image measurements that would be available in
closed-loop operation. The state update uses no future image data: each
correction uses only the current or earlier observation for that series.

## Parameters

| fit_label    | parameter                      |       value |   transformed_value |
|:-------------|:-------------------------------|------------:|--------------------:|
| all_data_fit | log_initial_leaf_area_cm2      |  1.54457    |          4.68596    |
| all_data_fit | log_light_extinction           | -0.287682   |          0.75       |
| all_data_fit | log_base_leaf_gain_cm2_per_day |  5.70378    |        300          |
| all_data_fit | leaf_gain_rabello_offset       |  0.05       |          0.05       |
| all_data_fit | leaf_gain_sungari_offset       | -0.05       |         -0.05       |
| all_data_fit | leaf_gain_replicate_2_offset   |  1.50608    |          1.50608    |
| all_data_fit | leaf_gain_age                  |  2.47818    |          2.47818    |
| all_data_fit | leaf_gain_daily_dli            |  0.903066   |          0.903066   |
| all_data_fit | leaf_gain_cumulative_dli       | -2.31879    |         -2.31879    |
| all_data_fit | leaf_gain_mean_ppfd            | -0.148691   |         -0.148691   |
| all_data_fit | leaf_gain_max_ppfd             | -1.14898    |         -1.14898    |
| all_data_fit | leaf_gain_cap_fraction         |  0.766061   |          0.766061   |
| all_data_fit | leaf_gain_self_shading         |  3          |          3          |
| all_data_fit | dry_intercept                  | -6.67734    |         -6.67734    |
| all_data_fit | dry_log_leaf_area              |  1.53851    |          1.53851    |
| all_data_fit | dry_rabello_offset             |  0.1        |          0.1        |
| all_data_fit | dry_sungari_offset             | -0.05       |         -0.05       |
| all_data_fit | dry_replicate_2_offset         | -0.0443551  |         -0.0443551  |
| all_data_fit | fresh_intercept                | -4.4489     |         -4.4489     |
| all_data_fit | fresh_log_leaf_area            |  1.70634    |          1.70634    |
| all_data_fit | fresh_rabello_offset           |  0.02       |          0.02       |
| all_data_fit | fresh_sungari_offset           | -0.05       |         -0.05       |
| all_data_fit | fresh_replicate_2_offset       |  0.00541917 |          0.00541917 |

