# Reviewer Revision Audit And Response Package

Manuscript: "PPFD/DLI scheduling effects on greenhouse lettuce growth, biomass, and light-to-growth modeling"

Prepared: 2026-06-17

This document is a strict technical revision package. It identifies where the current manuscript is not yet defensible, gives replacement wording, and separates required raw-log recalculation from text-only edits. It does not invent missing equipment or calibration details.

## 1. Critical Fixes Before Rewriting

### 1.1 PPFD/DLI recalculation and Peak 11 photoperiod

Current locations:

- Abstract: `manuscript_draft.tex:37`
- Treatment table and text: `manuscript_draft.tex:236-260`
- PPFD/DLI processing: `manuscript_draft.tex:301-307`
- Table 3 and interpretation: `manuscript_draft.tex:450-472`
- Light-use tables: `manuscript_draft.tex:540-578`
- Conclusions: `manuscript_draft.tex:796-798`

What must change:

- Recalculate all treatment-level light summaries from raw light logs using one consistent rule:
  - DLI = integrated total canopy PPFD over the treatment-specific 16-h photoperiod.
  - Mean PPFD = DLI x 1,000,000 / (16 x 3600) if the reported mean is the 16-h photoperiod mean.
  - Peak 11 photoperiod starts at 11:00 AM and ends at 3:00 AM the next calendar day.
  - The date label should be the photoperiod start date unless the raw controller log uses another documented convention.
- The current Peak 11 row is not internally self-consistent. In `master_daily_ppfd.csv`, Peak 11 has:
  - mean daily DLI = 17.198 mol m^-2 d^-1,
  - reported mean PPFD = 214.018 umol m^-2 s^-1,
  - expected 16-h mean PPFD = 298.583 umol m^-2 s^-1.
- The current Peak 11 `mean_ppfd` is consistent with averaging over logged sample count, not the stated 16-h photoperiod. Peak 11 has `n_measurements` often 221 or 270 instead of 192 samples expected for 16 h at 5-min intervals. This suggests that the raw Peak 11 log window includes extra samples around the across-midnight horizon or that the mean is using a different denominator from DLI.

Required recalculation from raw logs:

1. For each treatment-day, construct a 16-h photoperiod interval:
   - Always On, Always Off, Prediction, Heuristic, Peak 4:30: 04:30 to 20:30 local time.
   - Peak 11: 11:00 to 03:00 next calendar day.
2. Integrate the same PPFD series used for the mean:
   - total_PPFD = sunlight_PPFD + LED_PPFD where appropriate.
   - DLI = sum(total_PPFD x delta_t_seconds) / 1,000,000.
   - mean_PPFD = DLI x 1,000,000 / 57,600.
3. Report the number of raw samples actually used and the percent missing within the 16-h interval.
4. If a log has more or fewer than 192 five-minute samples, document whether it was clipped, interpolated, or excluded.

Change-log item:

- The revision must replace the current Table 3 light summaries with a photoperiod-consistent table and mark any unresolved treatment-day as "requires raw-log audit" rather than mixing denominator conventions.

### 1.2 Figure 4 cumulative DLI correction

Current locations:

- Figure 4 description and caption: `manuscript_draft.tex:474-481`
- Figure-generation code: `build_smart_ag_manuscript.py:1075-1090`

Audit result:

- Replicate-specific cumulative DLI curves do not decrease.
- The decrease in the averaged Figure 4 curve is caused by averaging cumulative curves across unequal replicate lengths. Replicate 1 has 28 days and Replicate 2 has 27 days. On day 28, only Replicate 1 remains, so the across-replicate mean can drop.
- The current plot is therefore a plotting/aggregation issue, not a true cumulative-sum issue.

What must change:

- Replace Figure 4 cumulative panel with one of:
  1. replicate-specific cumulative DLI curves for each treatment, or
  2. treatment means over common replicate days only, days 1-27, or
  3. a pooled treatment cumulative curve computed from pooled daily means with a fixed denominator.
- Preferred: show replicate-specific cumulative curves with thin lines and treatment means over common days with thick lines. This makes the unequal replicate length visible.

Replacement caption:

> Daily and cumulative DLI by lighting treatment. Daily values are treatment-day summaries over the treatment-specific 16-h photoperiod. Cumulative curves are shown separately by temporal replicate so cumulative DLI cannot decrease and so the 28-day Replicate 1 and 27-day Replicate 2 calendars are not averaged with changing denominators. Peak 11 values use the 11:00 AM to 3:00 AM photoperiod assigned to the start date. Values flagged as imputed or reconstructed from derived light sources are marked in the source data and should be treated as exploratory until the raw-log audit is complete.

Change-log item:

- The revised figure removes the impossible cumulative-DLI decrease by avoiding across-replicate cumulative averaging with changing denominators.

### 1.3 Table 3 light-source consistency

Current locations:

- Sensor/LED equations: `manuscript_draft.tex:204-212`
- PPFD/DLI processing: `manuscript_draft.tex:301-307`
- Table 3: `manuscript_draft.tex:452-470`

Audit result:

- Current `master_daily_ppfd.csv` data-source counts:
  - raw PPFD log: 214 treatment-days,
  - derived from sun PPFD: 108 treatment-days,
  - missing data source: 8 treatment-days.
- Always On and Always Off are derived from measured sun PPFD plus LED-state assumptions rather than independent treatment-zone PPFD logs.
- Peak 4:30 currently has lower mean replicate cumulative DLI than Always Off, which is physically suspicious if all zones saw comparable sunlight and Peak 4:30 received any LED supplementation. It may result from different light-source reconstruction, sensor assignment, missing LED contribution, or date/window mismatch.

What must change:

- Table 3 must split measured and derived quantities or add columns:
  - `light_source_basis`: raw treatment PPFD log vs derived sun plus LED state.
  - `solar_DLI`, `LED_DLI`, and `total_DLI`, if available.
  - `valid_days`, `imputed_days`, and `raw_log_audit_required`.
- If solar/LED separation is not recoverable from existing files, mark it as "requires recalculation from raw logs" and specify raw columns needed.
- Replace "Cumulative DLI" with "Mean replicate cumulative DLI" if values are averaged across the two temporal replicates, as the current table does.

Change-log item:

- The revised Table 3 must use consistent PPFD cap, DLI target, and photoperiod definitions, and it must disclose which treatment summaries are measured versus derived.

### 1.4 Observer validation redesign

Current locations:

- Abstract: `manuscript_draft.tex:37`
- Model methods: `manuscript_draft.tex:413-434`
- Model performance: `manuscript_draft.tex:612-646`
- Figure 10/11/12 text and captions: `manuscript_draft.tex:675-699`
- Discussion and conclusion: `manuscript_draft.tex:702-708`, `745`, `774`, `798`

What must change:

- The observer rows in Table 8 are filtered state reconstruction, not prediction, because they assimilate the current calibrated image target and are then evaluated against that same target.
- Report three modes:
  1. Open-loop prediction: PPFD/DLI inputs only after initialization.
  2. One-step-ahead prediction: assimilate images only through day k, forecast day k+1 before using the day k+1 image.
  3. Filtered reconstruction: assimilate day k image, then compare the post-update state with day k.
- Current output files contain a candidate pre-update forecast column:
  - `leaf_area_forecast_before_observer_cm2`.
  - All-data pre-update forecast versus target: R2 = 0.996, RMSE = 2.08 cm2.
  - LORO pre-update forecast versus target: R2 = 0.984 overall, RMSE = 4.27 cm2; held-out Replicate 1 R2 = 0.977; held-out Replicate 2 R2 = 0.989.
- However, these values are still evaluated against a harvest-calibrated target. If the held-out replicate's harvest mass was used to construct its target, these are not independent predictive validation. They can be reported only as "target reconstruction/consistency" unless calibration is nested inside each fold.

Change-log item:

- The revised manuscript must stop using observer-filtered R2 as evidence of predictive control capability and must relabel it as filtered reconstruction unless a nested one-step-ahead prediction analysis is run.

## 2. Section-By-Section Revision Plan

### Abstract

Required changes:

- Remove "calibrated to start from a zero planting baseline" from the abstract.
- Remove "p = 0.0000" and strong p-value claims.
- Replace "observer tracking remained high ... showing the model can track growth" with a distinction between open-loop prediction, one-step-ahead prediction, and filtered reconstruction.
- Avoid implying total DLI alone explains biomass.
- Do not include Peak 11/Table 3 values until PPFD/DLI recalculation is complete.

### Highlights

Current problematic lines: `manuscript_draft.tex:48-52`.

Required changes:

- Remove "Growth curves start from a zero planting baseline and increase smoothly."
- Replace "Dry mass and fresh mass increased with delivered PPFD/DLI" with a qualified statement.
- Replace "Dynamic DLI modeling supports stage-aware lighting control tests" with hypothesis-generating wording.

### Introduction

Required changes:

- Keep the lighting-control motivation.
- Downgrade H3 from an experiment-supported conclusion to a hypothesis.
- Clarify that the main contribution is integration of PPFD/DLI, imaging, and harvest endpoints, not proof of optimal stage-aware DLI.

### Materials and Methods

Required changes:

- Expand sensor, LED, logger, and camera details.
- Define the Peak 11 photoperiod explicitly as 11:00 AM to 3:00 AM next calendar day.
- State how across-midnight samples are date-labeled.
- State measured versus derived PPFD/DLI sources.
- Clarify treatment reassignment as position-bias mitigation, not full randomization.
- Clarify image-derived leaf-area categories:
  - raw image-derived leaf area,
  - processed image-derived leaf area,
  - daily leaf-area trajectory,
  - harvest-informed modeling target.
- Add full model reproducibility details:
  - objective function,
  - robust loss,
  - penalty,
  - parameter bounds,
  - optimizer,
  - initial values,
  - standardization,
  - observer gains,
  - full parameter table,
  - validation preprocessing.

### Results

Required changes:

- Replace Table 3 and Figure 4 after raw-log recalculation.
- Interpret DLI with solar and LED components separated where possible.
- Treat Figure 8 as a consistency check if harvest-informed leaf area is plotted.
- Split Table 8/model results into:
  - open-loop prediction,
  - one-step-ahead prediction, if nested and available,
  - filtered reconstruction.
- Remove p-value overclaiming from the main Results. Use descriptive effect sizes and plots.

### Discussion

Required changes:

- State that Prediction and Heuristic are promising adaptive candidates but not statistically separable with only two temporal replicates.
- Do not claim total DLI alone explains biomass.
- State that stage-aware DLI is a hypothesis for future randomized testing.
- Treat treatments with derived PPFD/DLI as exploratory until raw-log audit is complete.

### Conclusion

Required changes:

- Replace "confirming the strong role of cumulative photon delivery" with a qualified statement that PPFD/DLI scheduling and LED supplementation were associated with biomass differences, while total DLI alone was insufficient.
- Replace predictive claims from observer reconstruction with a filtering/reconstruction statement.

### Tables/Figures

Required changes:

- Table 2: clarify Peak 11 photoperiod and run-time versus photo-time.
- Table 3: mandatory recalculation.
- Figure 4: mandatory replot.
- Figure 6: overlay raw observations and mark imputed/smoothed segments.
- Figure 8: replot with raw independent image endpoint if possible; otherwise label as consistency check.
- Figures 10/11: relabel observer outputs as filtered reconstruction unless pre-update predictions are used.
- Figure 12: carry caution about DLI alone into main text.

### Supplementary Material

Required additions:

- Full raw-log light summary audit table.
- Sample-count and missingness table for every treatment-day.
- Image counts by replicate, treatment, camera, and date.
- Model parameter bounds, optimizer settings, initial values, and full fitted vector.
- Validation-protocol table showing what information is available at each prediction time.

## 3. Replacement Text

### 3.1 Abstract

Use after Table 3 and Figure 4 are recalculated. Bracketed values require recalculation from raw logs.

> Supplemental-lighting strategies alter both the timing and amount of photosynthetic photon flux density (PPFD) delivered to greenhouse lettuce, but treatment comparisons are difficult when sunlight, LED supplementation, plant sensing, and harvest endpoints are not analyzed together. This study compared six PPFD/DLI scheduling strategies, Always On, Always Off, Prediction, Heuristic, Peak 4:30, and Peak 11, in a greenhouse lettuce experiment with two temporal replicates and three cultivars. Treatment positions were reassigned between replicates to reduce fixed camera/bench position bias. A 17 mol m^-2 d^-1 controller target, a 261 umol m^-2 s^-1 LED command cap, selected camera images, PPFD/DLI records, and harvest dry/fresh mass were integrated. PPFD/DLI summaries were recalculated over treatment-specific 16-h photoperiods, including an 11:00 AM to 3:00 AM window for Peak 11 [insert recalculated Table 3 values]. Processed image-derived leaf-area trajectories were used as daily growth records, and harvest-informed targets were used only for modeling analyses where explicitly stated. Always On produced the largest harvest biomass, while Prediction and Heuristic were promising adaptive treatments; however, total cumulative DLI alone did not explain all biomass differences because sunlight-only and LED-supplemented treatments could have similar total DLI but different biomass. A nonlinear biomass-state model was evaluated in open-loop prediction, one-step-ahead prediction, and filtered state-reconstruction modes. Open-loop prediction tested light-input-only forecasting, whereas filtered reconstruction assimilated camera measurements and should not be interpreted as independent prediction. The two-temporal-replicate design supports exploratory treatment comparisons and motivates future stage-dependent DLI experiments, but it does not prove an optimal stage-aware DLI strategy.

Change-log item:

- Removes unsupported causal and predictive claims; separates DLI recalculation, adaptive-treatment interpretation, and filtered reconstruction from prediction.

### 3.2 H3

Replace current H3 at `manuscript_draft.tex:197-199` with:

> H3 was revised as a hypothesis-generating objective: the daily growth model was used to examine whether stage-dependent DLI schedules are worth testing in a future randomized experiment. The present experiment did not independently randomize early- and late-stage DLI and therefore cannot prove an optimal stage-specific DLI strategy.

Change-log item:

- Downgrades H3 from a demonstrated result to a future-test hypothesis.

### 3.3 Lighting treatment description

Replace or revise `manuscript_draft.tex:236-260`:

> Six lighting strategies were assigned to six greenhouse treatment zones in each temporal replicate. Treatment positions were reassigned between Replicate 1 and Replicate 2 to reduce confounding between treatment effects and fixed camera/bench position. Because the greenhouse layout imposed physical constraints, this reassignment should be interpreted as position-bias mitigation rather than complete randomization. Always On applied the LED command cap during the defined 16-h photoperiod. Always Off received no supplemental LED command and served as the sunlight-only baseline. Prediction used the Markov-chain sunlight forecast and a linear program to schedule LED command over the remaining photoperiod. Heuristic used a forecast-free DLI catch-up rule. Peak 4:30 used the peak-penalized optimization beginning at 04:30. Peak 11 used the same peak-penalized optimization but with the 16-h photoperiod defined from 11:00 AM to 3:00 AM on the next calendar day; daily DLI for Peak 11 was assigned to the photoperiod start date.

Change-log item:

- Defines Peak 11 across-midnight handling and avoids claiming full randomization.

### 3.4 Treatment-position reassignment/randomization statement

Use in Methods and again in Limitations:

> Treatment positions were reassigned between the two temporal replicates to reduce confounding between treatment effects and fixed camera/bench position. Because the greenhouse layout imposed physical constraints and only two temporal replicates were available, this reassignment reduces position bias but does not provide the same inferential strength as full randomized block replication across many independent crop cycles.

Change-log item:

- Correctly frames the design as position-bias mitigation.

### 3.5 PPFD/DLI measurement and sensor description

Replace current sensor paragraph at `manuscript_draft.tex:204-212` after missing details are supplied:

> Canopy-level PPFD was measured with four Apogee SQ-500-SS full-spectrum quantum sensors distributed along the experimental block [insert exact zone mapping, mounting height, and sensor orientation]. Sensor voltage was logged every [insert interval] by [insert logger/controller model]. Voltage was converted to PPFD as PPFD_sens(t) = k_s[V_sens(t)-V_dark], where k_s = [insert manufacturer or calibration factor] umol m^-2 s^-1 mV^-1 and V_dark is the dark offset. If sensor-specific calibration coefficients were used, each sensor was converted with its own coefficient; otherwise, the common coefficient is an approximation and is treated as a measurement limitation. Because four sensors served six lighting zones, not every treatment had an independent dedicated PPFD sensor. Treatment-day PPFD was therefore classified as directly logged, assigned from a mapped sensor, or derived from measured sunlight plus LED-state assumptions. Derived treatment PPFD/DLI values are reported as exploratory and are flagged in the analysis table.

Change-log item:

- Adds reproducibility detail and distinguishes measured from derived light data.

### 3.6 Camera/imaging system description

Replace or expand `manuscript_draft.tex:311-318`:

> Twelve fixed cameras were arranged as six two-camera modules, with each module viewing one treatment zone within a replicate. For each camera, the reproducibility record should include camera make/model, lens or focal length, image resolution, mounting height, viewing angle, approximate distance to the canopy, image-capture schedule, and whether images were captured under sunlight, LEDs, or standardized lighting. Candidate images were grouped by date and camera; when multiple sweeps were available, the selected daily image was chosen using readability, blur/sharpness, exposure, contrast, resolution, and green-plant signal criteria. Leaf area was estimated from pot-level regions using color-based segmentation and a 4-inch pot-diameter scale reference. Figure 3 shows qualitative examples of selected images only; it should not be interpreted as a segmentation-validation figure unless segmentation overlays are added.

Change-log item:

- Adds the required imaging-method details and prevents raw photo examples from being overinterpreted.

### 3.7 Table 3 interpretation

Replace `manuscript_draft.tex:450-472` after recalculation:

> Table 3 summarizes light delivery using the same treatment-specific photoperiod definition for DLI and mean PPFD. Cumulative DLI is reported as the mean replicate cumulative DLI unless otherwise noted. Peak 11 was integrated from 11:00 AM to 3:00 AM on the next calendar day and assigned to the photoperiod start date. Values derived from measured sunlight plus LED-state assumptions are flagged separately from values computed from treatment-specific raw PPFD logs. The table shows that lighting treatments differed in total photon delivery, LED-supplementation pattern, and PPFD timing. However, total cumulative DLI alone did not explain all biomass differences, so the biological interpretation considers total DLI, LED-supplied DLI, solar contribution, PPFD distribution, cultivar, and replicate together.

Change-log item:

- Removes unsupported "DLI alone" language and fixes the ambiguity in cumulative DLI.

### 3.8 Image-target construction

Replace `manuscript_draft.tex:322-324` and revise model methods:

> The image workflow produced several distinct variables. Raw image-derived leaf area refers to the direct output of the image-processing pipeline before biological smoothing or harvest checks. Processed image-derived leaf area refers to measurements retained after image-quality, pot-visibility, segmentation-confidence, and reliability filtering. Daily leaf-area trajectories refer to treatment/cultivar time series after documented gap filling and monotone smoothing. Harvest-informed modeling targets were constructed only for model fitting and consistency checks when destructive dry and fresh mass were used to constrain the final trajectory. These harvest-informed targets are not independent image measurements and are not used as independent validation of the image pipeline.

Change-log item:

- Separates raw image measurements, processed image measurements, smoothed trajectories, and harvest-informed targets.

### 3.9 Figure 8 interpretation

Replace `manuscript_draft.tex:584-590`:

> Figure 8 provides a consistency check between the final leaf-area trajectory used for modeling and destructive harvest biomass. Because harvest biomass contributed to construction of the modeling target, this relationship should not be interpreted as independent validation of the image-analysis pipeline. A separate validation of image-derived leaf area requires raw or independently processed image-area endpoints that were not adjusted using harvest dry or fresh mass.

Replacement caption:

> Consistency between final daily leaf-area trajectory and destructive harvest biomass. Each point represents one replicate-treatment-cultivar group. Because harvest biomass was used during construction of the modeling target, the relationship is a consistency check, not an independent validation of the image-analysis pipeline. Independent image validation requires raw or processed image-derived endpoints that were not adjusted with harvest information.

Change-log item:

- Prevents circular validation language.

### 3.10 Model validation

Replace model-results interpretation at `manuscript_draft.tex:612-646`:

> Model performance was reported in three modes. Open-loop prediction used fitted parameters and realized PPFD/DLI inputs after initialization, without image assimilation during the prediction horizon. One-step-ahead prediction used image observations only through day k and evaluated the pre-update forecast for day k+1 before the day k+1 image was assimilated. Filtered reconstruction assimilated the day k image and evaluated the post-update state against the day k target; this mode reconstructs the daily crop state and is not independent prediction. The high observer-filtered R2 values should therefore be interpreted as evidence that camera assimilation can reconstruct the crop state, not as evidence that PPFD/DLI inputs alone can forecast growth. If harvest-informed targets are used, leave-one-replicate-out calibration must be nested: target-construction and image-to-biomass mappings must be fitted on the training replicate only and then applied to the held-out replicate.

Change-log item:

- Separates prediction from filtering and addresses leakage risk.

### 3.11 Statistical analysis

Replace `manuscript_draft.tex:438-439`:

> Lighting treatment was applied at the greenhouse zone level within temporal replicate. Plant, pot, cultivar, and camera observations within a treatment zone are therefore subsamples or technical/biological observations within the zone, not independent lighting-treatment replicates. The primary treatment summaries were computed at the treatment-zone-by-replicate level. Because only two temporal replicates were available, treatment inference was treated as exploratory. We report treatment-level effect sizes, replicate-specific treatment means, and cultivar-stratified descriptive summaries. Where formal tests are shown, they are labeled exploratory and interpreted with caution; p-values are not used as confirmatory evidence of treatment separability. Cultivar effects are described separately because cultivar is a crossed biological factor, not a source of independent lighting replication.

Change-log item:

- Corrects the experimental unit and downgrades inflated p-value claims.

### 3.12 Limitations

Replace `manuscript_draft.tex:786-788` with:

> Several limitations should be considered. First, the experiment included only two temporal replicates, so treatment inference is exploratory even though treatment positions were reassigned between replicates to reduce fixed position bias. Second, PPFD/DLI summaries require a treatment-specific raw-log audit, especially for Peak 11 across-midnight integration and for treatments represented by derived sunlight plus LED-state assumptions rather than dedicated zone sensors. Third, image-derived leaf area involved image selection, segmentation, pot-scale assumptions, cultivar/pot mapping, gap filling, smoothing, and in some model targets harvest-informed endpoint checking; these steps must be separated clearly and should not be presented as independent validation when harvest information is used. Fourth, observer-filtered model performance is filtered reconstruction, not standalone prediction. Fifth, stage-aware DLI remains a hypothesis for future experiments because early- and late-stage DLI were not independently randomized in the present design.

Change-log item:

- Adds limitations required by the reviewer and removes overclaiming.

### 3.13 Conclusion

Replace `manuscript_draft.tex:796-798`:

> This study integrated treatment-specific lighting records, greenhouse images, and destructive harvest measurements to evaluate six lettuce lighting schedules. Always On produced the largest harvest biomass, while Prediction and Heuristic were promising adaptive strategies in the current exploratory dataset. However, total cumulative DLI alone did not explain all biomass differences, and light-delivery summaries must distinguish solar contribution, LED supplementation, measured PPFD, and derived PPFD. The nonlinear biomass-state model provides a useful framework for connecting daily light inputs with crop state, but observer-filtered results should be interpreted as state reconstruction unless one-step-ahead or open-loop prediction protocols are used. The present results motivate a future experiment that directly randomizes stage-dependent DLI schedules, validates treatment-specific PPFD sensing, and uses camera measurements prospectively for crop-state feedback.

Change-log item:

- Qualifies treatment, DLI, model, and stage-aware claims.

## 4. Table And Figure Changes

| Item | Required action | Current problem | Replacement or note |
|---|---|---|---|
| Table 2 | Revise or split into treatment assignment and controller settings | Peak 11 run time/photo time can be misread; "Energy-minimizing" is inaccurate if only LED command is minimized | Use "command-minimizing LP"; define Peak 11 11:00-03:00 photoperiod |
| Table 3 | Mandatory recalculation | Peak 11 DLI and mean PPFD use different denominators; measured and derived values are mixed | Recompute from raw logs; split solar, LED, total DLI if available; rename cumulative as mean replicate cumulative DLI |
| Figure 1 | Caption revision and possible annotations | Does not fully document sensors, LEDs, camera pairs, treatment zones, reassignment | Add or describe sensor positions, camera pairs, LED zones, treatment reassignment |
| Figure 3 | Add segmentation overlays if available | Raw photos are qualitative but may be read as validation | If no overlays, caption must say qualitative examples only |
| Figure 4 | Mandatory replot | Averaged cumulative curve can decrease due to unequal replicate lengths | Use replicate-specific curves or common days 1-27 |
| Figure 5 | Reinterpret after Table 3 recalculation | Depends on current PPFD/DLI summaries | Do not finalize until Table 3 is corrected |
| Figure 6 | Add raw observations and processing marks | Smoothed/gap-filled curves hide data processing | Overlay raw/processed points; mark imputed/smoothed segments |
| Figure 7 | Caption revision | Treatment bars may imply more replication than exists | State cultivar rows are not independent lighting replicates |
| Figure 8 | Replot or relabel | Current harvest-informed endpoint makes it circular as validation | Prefer raw image endpoint. If not, label as consistency check |
| Figures 10-11 | Relabel | Observer results are filtered reconstruction, not prediction | Use separate open-loop, pre-update one-step-ahead, and filtered panels |
| Figure 12 | Text integration | Shows DLI alone does not explain all outcomes | Carry this caution into Abstract, Results, Discussion, Conclusion |

## 5. Statistical Reanalysis Plan

### Experimental unit

- Lighting treatment was applied to a greenhouse zone within a temporal replicate.
- The primary lighting experimental unit is therefore treatment-zone-by-replicate, not pot, plant, camera, or cultivar row.
- There are only two temporal replicate blocks, so confirmatory treatment p-values are not well supported.

### Recommended analysis hierarchy

1. Primary descriptive analysis:
   - plot treatment means separately for Replicate 1 and Replicate 2;
   - show cultivar-stratified points within each treatment;
   - report treatment effect sizes and replicate consistency.
2. Block-aware permutation:
   - test treatment labels permuted within each temporal replicate, respecting any greenhouse layout constraints;
   - use a treatment contrast or rank statistic;
   - with two blocks, report as exploratory.
3. Mixed model only as sensitivity:
   - possible form: outcome ~ treatment + cultivar + (1|replicate) or outcome ~ treatment + cultivar + replicate;
   - cluster uncertainty at treatment-zone-by-replicate if plant-level data are used;
   - do not present denominator df as if 36 cultivar rows were independent lighting replicates.
4. Report p-values:
   - replace `p = 0.0000` with `p < 0.001`;
   - move p-values out of Abstract;
   - emphasize effect sizes and uncertainty.

Position-bias statement:

> Treatment-position reassignment between replicates reduces the risk that a treatment effect is simply a fixed bench/camera effect. It does not increase the number of independent temporal replicates beyond two and does not by itself provide full randomized-block inference.

## 6. Model-Validation Reanalysis Plan

### Mode 1: Open-loop prediction

Available information at prediction time:

- fitted parameters from training data;
- initial state or first allowed measured state;
- realized PPFD/DLI inputs if retrospective prediction is claimed, or forecast PPFD/DLI inputs if prospective control prediction is claimed.

Not allowed:

- image observations after initialization;
- held-out replicate harvest mass;
- held-out replicate target calibration.

Report:

- daily leaf-area target error;
- terminal dry/fresh mass error;
- held-out replicate performance.

### Mode 2: One-step-ahead prediction

Available information at prediction time:

- images through day k;
- state corrected through day k;
- PPFD/DLI for day k+1 if retrospective one-step prediction, or forecast PPFD/DLI if prospective.

Not allowed:

- day k+1 image before prediction;
- day k+1 target before prediction.

Current candidate:

- `leaf_area_forecast_before_observer_cm2` in observer prediction files can be used as a pre-update forecast if the code confirms that it is computed before assimilating the same-day image.
- Current non-independent metrics against the harvest-informed target:
  - all-data pre-update R2 = 0.996, RMSE = 2.08 cm2;
  - LORO pre-update R2 = 0.984, RMSE = 4.27 cm2;
  - held-out Replicate 1 R2 = 0.977;
  - held-out Replicate 2 R2 = 0.989.
- These should not be called independent prediction until target calibration is nested within training folds.

### Mode 3: Filtered state reconstruction

Available information:

- current day image/target is assimilated.

Interpretation:

- This mode reconstructs state. It is useful for feedback control and state estimation.
- It is not independent prediction.

Caption requirement:

> Filtered reconstruction assimilates the current image-derived target before evaluation. These metrics quantify state-reconstruction accuracy, not open-loop forecasting accuracy.

### Leave-one-replicate-out leakage control

Required nested protocol:

1. Split by held-out replicate.
2. Fit image-to-biomass or harvest-informed calibration only on the training replicate.
3. Apply the fitted calibration to held-out image data without using held-out harvest mass.
4. Fit model parameters only on training replicate.
5. Evaluate held-out daily targets and terminal harvest data.
6. If steps 2-3 cannot be done, label LORO results as reconstruction/consistency only.

## 7. Equipment-Detail Checklist

Ask the experiment team for the following before final Methods text is submitted.

### Sensors and logging

- Exact Apogee SQ-500-SS sensor serial numbers.
- Sensor placement map relative to six treatment zones.
- Sensor mounting height, orientation, and distance from canopy.
- Logger/controller model and raw-log column names.
- Logging interval and whether timestamps are local time or UTC.
- Voltage-to-PPFD calibration source for `k_s = 100`.
- Calibration date and whether manufacturer calibration files exist.
- Dark offset or zero correction procedure.
- Sensor-specific calibration coefficients or confirmation that one common coefficient was used.
- Mapping from four sensors to six zones and treatment-days.

### LED system

- LED fixture make/model and spectral distribution.
- Fixture layout and number of fixtures per zone.
- LED mounting height and distance to canopy.
- PWM command range and raw PWM column names.
- Calibration source for `gamma = 261.29`.
- Whether `gamma` is global or zone-specific.
- Whether LED PPFD cap was exactly 261 or rounded from 261.29 in control logs.

### PPFD/DLI raw-log audit

- Raw timestamped PPFD, PWM, sunlight, and LED-command columns.
- Exact rule for assigning across-midnight Peak 11 samples to dates.
- Missing-sample handling rule.
- Whether daily summaries were generated before or after clipping to photoperiod.
- Whether `mean_ppfd` in daily summaries used raw sample count or nominal photoperiod denominator.

### Cameras and images

- Camera make/model.
- Lens/focal length.
- Image resolution.
- Mounting height and angle.
- Approximate camera-to-canopy distance.
- Capture schedule and sweep count per day.
- Lighting condition during images.
- Whether exposure/white balance were fixed.
- Number of usable images by replicate, treatment, camera, and day.
- Segmentation thresholds or model details.
- Pot layout and cultivar map per camera/replicate.

### Crop/environment

- Greenhouse temperature, humidity, CO2, irrigation, nutrient solution, substrate, and plant spacing.
- Confirmation of sowing/transplant/harvest dates.
- Final plant counts per treatment/cultivar/replicate.

## 8. Final Response-To-Reviewers Table

| Reviewer issue | Manuscript location | Action taken or required | Revised wording or analysis | Remaining limitation |
|---|---|---|---|---|
| A. Table 3 PPFD/DLI inconsistency and Peak 11 photoperiod | Lines 450-466; `master_daily_ppfd.csv` | Requires recalculation from raw logs. Peak 11 must use 11:00-03:00 16-h window. | Replace Table 3 with photoperiod-consistent DLI and mean PPFD. Current Peak 11 expected 16-h mean PPFD is 298.6, not 214.0. | Raw-log clipping/date assignment must be confirmed. |
| B. Figure 4 cumulative DLI drop | Lines 474-481; `build_smart_ag_manuscript.py:1075-1090` | Replot cumulative DLI by replicate or common days only. | Caption should state replicate-specific cumulative curves or common-day averaging. | None if replot is done. |
| C. Treatment-light consistency | Lines 204-212, 301-307, 452-470 | Recalculate with PPFD_max = 261 and DLI target = 17; separate measured/derived sources. | Add solar_DLI, LED_DLI, total_DLI if recoverable. | Requires raw PWM and sensor mappings. |
| D. Always Off DLI versus biomass | Lines 540-578, 713, 796 | Qualify DLI interpretation. | "Total DLI alone did not explain all biomass differences." | Need solar/LED split to explain mechanism. |
| E. Measured versus derived PPFD/DLI | Lines 204-212, 307 | Expand Methods. | State four sensors served six zones; derived baseline treatments are exploratory. | Exact sensor placement/calibration missing. |
| F. Camera/imaging detail | Lines 311-318 | Expand Methods and Figure 1/3 captions. | Add camera make/model, geometry, image schedule, image counts. | Equipment details missing. |
| G. Position-bias mitigation | Lines 202, 216-221, 258 | Revise wording. | "Position-bias mitigation rather than complete randomization." | Only two temporal replicates remain. |
| H. Image-derived target and harvest checking | Lines 322-334 | Separate raw, processed, trajectory, and harvest-informed target. | Use careful terminology; remove zero-baseline emphasis from abstract/highlights. | Pot/cultivar mapping still needs validation. |
| I. Figure 8 validation problem | Lines 584-590 | Relabel or replot. | Treat current Figure 8 as consistency check, not independent validation. | Raw final image endpoint only available for 17 final rows. |
| J. Observer prediction issue | Lines 612-646, 675-699 | Split validation modes. | Open-loop prediction, one-step-ahead prediction, filtered reconstruction. | Current observer R2 is reconstruction. |
| K. LORO leakage risk | Lines 618-642 | Add nested calibration protocol. | Do not call LORO independent if held-out harvest informed target. | Need fold-specific target calibration. |
| L. Experimental unit | Lines 438, 492, 612 | Reframe inference. | Use treatment-zone-by-replicate units; p-values exploratory. | Two replicates limit inference. |
| M. Stage-aware DLI overclaim | Lines 706-708, 780-782, 798 | Downgrade. | "Hypothesis for future stage-dependent DLI testing." | No direct early/late DLI randomization. |
| N. Model reproducibility | Lines 330-434, 648-673 | Add objective, loss, bounds, optimizer, gains, standardization. | Add full parameter/protocol supplementary table. | Uncertainty analysis not yet complete. |
| O. Equation audit | Lines 204-299, 330-434 | Revise notation/units. | Fix Eq. 1-20 notes listed in prompt; avoid energy-minimization wording unless energy is modeled. | Requires calibration details for Eqs. 1-3. |
| P. Figures/tables | Multiple | Recalculate or relabel. | Mandatory Table 3 and Figure 4 updates; relabel Figures 8, 10, 11. | Some figures need regenerated data. |
| Q. Abstract/highlights/conclusion | Lines 37, 46-52, 794-798 | Rewrite after recalculation. | Use qualified, exploratory, source-aware wording. | Final numeric abstract depends on raw-log audit. |
| R. Minor cleanup | Frontmatter and backmatter | Replace placeholders, remove red boxes, standardize names, shorten nomenclature. | Use Always On, Always Off, Prediction, Heuristic, Peak 4:30, Peak 11. | Requires author/funding/data statements from user. |

## 9. Immediate Implementation Priority

1. Recalculate Table 3 from raw logs with Peak 11 11:00-03:00 integration.
2. Regenerate Figure 4 as replicate-specific or common-day cumulative DLI.
3. Replace abstract/highlights/conclusion with qualified text.
4. Split model metrics into open-loop, one-step-ahead, and filtered reconstruction.
5. Add sensor/camera/equipment details or insert explicit "details unavailable" limitations.
6. Replace inflated treatment-inference language with treatment-zone-by-replicate descriptive summaries.

