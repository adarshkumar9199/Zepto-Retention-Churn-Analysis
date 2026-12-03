# Business Readout & Experiment Plan

## Executive summary

This project is a reproducible synthetic quick-commerce retention case study. It creates 100,000 simulated users and transaction-level orders over 60 days, applies a Day-30 RFM classification, and models a hypothetical retention intervention.

**It is not Zepto internal data.** The segment sizes, order patterns, fixed-window activity targets and financial assumptions are constructed for an analytical demonstration. They are not estimates of Zepto's actual customer base or business performance.

## What the simulated dataset shows

1. **The simulated customer base is heavily weighted toward low-frequency users.** The Lapsed / One-Timers segment contains 58,200 users (58.2%) and contributes 22.56% of simulated 30-day GMV.
2. **High-value segments contribute a disproportionate share of simulated GMV.** Champions represent 8.0% of users and 31.89% of GMV; Loyalists represent 12.0% of users and 23.10% of GMV.
3. **Later-window activity is lower in the constructed dataset.** The share active in Days 58–60 is 16.80%, compared with 24.50% in Days 28–30.
4. **Early frequency is associated with later activity in this simulation.** The Days 58–60 active rate is 52.3% for users with at least three orders in Days 0–21 and 5.6% for users with exactly one early order. This is descriptive, not causal.

## Suggested retention hypotheses

These are hypotheses to test, not proven business recommendations:

| Segment | Possible test | Primary success metric | Guardrail |
|---|---|---|---|
| Lapsed / One-Timers | Test a time-limited second-order nudge, with a relevant category or basket incentive | 30-day second-order conversion | Incremental contribution after incentive |
| At-Risk Slipping | Test a personalised win-back message based on prior category/basket behaviour | Reactivation within 14 days | Unsubscribe/opt-out rate and net contribution |
| Promising New | Test onboarding reminders and a useful next-purchase recommendation | Second-to-third order conversion | Discount cost per incremental order |
| Loyalists | Test replenishment reminders or convenience-led bundles | Orders per active user | Margin and cannibalisation |
| Champions | Test early access, service benefits or non-discount recognition | Retention and contribution per user | Benefit cost and experience quality |

Avoid blanket discounts. Evaluate incremental behaviour and contribution, not just gross order lift.

## Experiment design

A practical next step would be a randomised controlled test for one segment and one intervention:

1. Define eligibility before treatment assignment using a fixed observation window.
2. Randomly assign eligible users to treatment and control, stratified by prior order frequency or value where appropriate.
3. Keep the control experience unchanged; avoid overlapping campaigns that contaminate assignment.
4. Pre-register one primary metric (for example, 14-day repeat purchase rate) and guardrails such as net contribution, opt-outs and refunds.
5. Estimate the minimum detectable effect and sample size using a baseline measured from real, eligible users.
6. Run through the full outcome window, check sample-ratio mismatch and data quality, then estimate the intention-to-treat effect with confidence intervals.
7. Scale only if incremental contribution is positive and guardrails remain acceptable.

The script's sample-size calculation is illustrative and depends on its stated baseline, target rate, power and significance assumptions. It should be recalculated using real experiment inputs before deployment.

## Scenario economics: interpretation

The model assumes 80,005 incremental orders and ₹75 CM2 per incremental order. It calculates ₹60.00 lakh gross CM2 lift, ₹15.77 lakh CRM/wallet cost and ₹44.24 lakh net incremental CM2 (280.6% scenario ROI).

These outputs are mechanically derived from assumptions, not measured campaign effects. The model is incomplete if relevant costs are omitted (for example, fulfilment, delivery-fee waivers, offer cannibalisation, refunds, taxes or subscription effects). Treat it as a sensitivity/scenario exercise, not a forecast or investment case.

## Methodology caveat

The Python generator uses predefined customer archetypes and controlled allocation of order days to satisfy specified segment counts and fixed-window activity targets. This makes it useful for demonstrating reproducible data generation, metric calculation, validation and business interpretation. It does **not** make the resulting rates statistically representative of a real quick-commerce customer population. In particular, fixed-window rates are design targets embedded in the simulation, not independently discovered behavioural benchmarks.

## Suggested interview explanation

"I built a synthetic transaction-level dataset for 100,000 users over 60 days. I used Python, NumPy and pandas to generate orders, then created RFM segments and measured repeat activity across fixed windows. The main analytical takeaway from the simulation was that a relatively small Champions segment contributed a large share of GMV, while the Lapsed / One-Timers segment represented most users. I then translated those patterns into segment-specific retention hypotheses and modelled a hypothetical CRM scenario. I clearly labelled the data and financial outputs as synthetic, and I would validate any real intervention with a randomised experiment."
