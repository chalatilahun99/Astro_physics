
# Astro_physics

A Python research pipeline that simulates uneven astronomical light curves with cadence gaps, red noise, injected signals and instrumental artifacts. It combines Lomb-Scargle periodogram power, physics-informed features, anomaly scoring and epistemic triage checks to separate astrophysical candidates from instrumental noise. Built by Chala Tilahun Kebaba.

## Research proposal

[Physics-Informed Anomaly and Periodicity Discovery in Noisy Astronomical Light Curves (PDF)](Physics-Informed_Anomaly_Research_Proposal_with_GitHub_link.pdf)

The proposal is dated December 15, 2024 and grew out of Unit One of the Ethiopian Grade 11 physics curriculum. The code and figure in this repository were uploaded to GitHub in December 2026.

## Example output

![Light-curve anomaly and triage pipeline output](light_curve_research_pipeline.png)

The figure shows an injected stellar flare with a cadence gap and red noise, an instrumental zero-point step artifact, anomaly scores for the full physics features compared with an ablation, and periodogram power across test cases.

## Features

- Simulated light curves with uneven sampling, cadence gaps and red noise
- Injected astrophysical signals and instrumental artifacts such as zero-point jumps and cosmic-ray spikes
- Lomb-Scargle periodogram power for period finding
- Physics-informed features compared with an ablated feature set
- Isolation Forest anomaly scoring
- Epistemic triage checks that test whether a high anomaly score comes from a real signal or from an instrument effect

## How to run

1. Install Python 3.
2. Install the libraries imported at the top of `Astro_physics.py`.
3. Run `python Astro_physics.py`

## What I am learning from it

- How astronomers handle noisy, unevenly sampled time-series data
- Why a high anomaly score is a clue and not proof of a discovery
- How to compare a model with and without physical features
- How to write clean, repeatable Python code for an experiment

## Technologies

Python, NumPy-style scientific computing, machine learning anomaly detection

## Note

This is a student research project made for learning.
