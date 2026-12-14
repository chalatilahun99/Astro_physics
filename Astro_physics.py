import time
import tracemalloc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler


RESEARCH_METADATA = {
    "researcher": "Chala Tilahun Kebaba",
    "grade_level": "Grade 11",
    "initiated": "November 2024",
    "proposal_date": "December 15, 2024",
    "curriculum_origin": "Unit 1 - Ethiopian Grade 11 Physics Curriculum",
    "academic_pillars": [
        "Physics (Astrophysics Concentration)",
        "Computer Science",
        "Engineering Pathways",
        "Philosophy (Epistemology & Triage)",
    ],
}


def generate_light_curve(
    seed: int = 42,
    n_obs: int = 240,
    signal_type: str = "none",
    snr_scale: float = 1.0,
    red_noise_scale: float = 1.0,
    artifact: str | None = None,
) -> pd.DataFrame:
    """Generate an unevenly sampled light curve {(t_i, f_i, sigma_i)}."""
    rng = np.random.default_rng(seed)

    # Irregular timestamps (days) over 140 days with a cadence gap (50d to 72d)
    raw_t = np.sort(rng.uniform(0.0, 140.0, size=n_obs + 80))
    gap_mask = ~((raw_t > 50.0) & (raw_t < 72.0))
    t = raw_t[gap_mask][:n_obs]
    m = len(t)

    # Heteroscedastic measurement uncertainties + AR(1) red noise
    sigma = rng.uniform(0.008, 0.022, size=m) * snr_scale
    red = np.zeros(m)
    phi = 0.86
    for i in range(1, m):
        dt = max(t[i] - t[i - 1], 0.1)
        rho = phi ** min(dt, 6.0)
        red[i] = (
            rho * red[i - 1]
            + np.sqrt(max(1.0 - rho**2, 1e-4))
            * rng.normal(0.0, 0.012 * red_noise_scale)
        )

    flux = 1.0 + red + rng.normal(0.0, sigma)

    # Inject astrophysical signals
    if signal_type == "periodic":
        period = 8.2
        flux += 0.055 * np.sin(2.0 * np.pi * t / period) + 0.02 * np.cos(4.0 * np.pi * t / period)
    elif signal_type == "eclipse":
        t_mid, width = 85.0, 1.6
        flux -= 0.085 * np.exp(-0.5 * ((t - t_mid) / width) ** 2)
    elif signal_type == "flare":
        t0 = 34.0
        mask = t >= t0
        flux[mask] += 0.14 * np.exp(-(t[mask] - t0) / 2.4)
    elif signal_type == "microlensing":
        t_peak, t_e = 96.0, 7.5
        u = np.sqrt(0.35**2 + ((t - t_peak) / t_e) ** 2)
        magnification = (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))
        flux += 0.06 * (magnification - 1.0)

    # Inject instrumental nuisances / artifacts
    if artifact == "cosmic_ray_spike":
        flux[m // 3] += 0.28
    elif artifact == "zero_point_jump":
        flux[t > 75.0] += 0.085
    elif artifact == "baseline_ramp":
        flux += 0.0007 * (t - np.mean(t))
    elif artifact == "blending_dilution":
        flux = 0.72 * flux + 0.28 * 1.0

    return pd.DataFrame({"t": t, "flux": flux, "sigma": sigma})


def lomb_scargle_peak_power(t: np.ndarray, y: np.ndarray, dy: np.ndarray) -> float:
    """Compute weighted least-squares periodogram peak power for periods in [2, 40] days."""
    w = 1.0 / np.maximum(dy**2, 1e-8)
    w = w / np.sum(w)
    y_centered = y - np.sum(w * y)
    denom = np.sum(w * (y_centered**2))
    if denom <= 1e-12:
        return 0.0

    periods = np.linspace(2.0, 40.0, 120)
    best_power = 0.0
    for p in periods:
        omega = 2.0 * np.pi / p
        tau = (
            np.arctan2(np.sum(w * np.sin(2.0 * omega * t)), np.sum(w * np.cos(2.0 * omega * t)))
            / (2.0 * omega)
        )
        arg = omega * (t - tau)
        c, s = np.cos(arg), np.sin(arg)
        c_norm, s_norm = np.sum(w * c**2), np.sum(w * s**2)
        if c_norm > 1e-10 and s_norm > 1e-10:
            p_c = (np.sum(w * y_centered * c) ** 2) / c_norm
            p_s = (np.sum(w * y_centered * s) ** 2) / s_norm
            power = (p_c + p_s) / denom
            best_power = max(best_power, float(power))
    return min(best_power, 1.0)


def extract_physics_features(df: pd.DataFrame, include_physics: bool = True) -> dict:
    """Extract statistical features plus optional physics/cadence descriptors."""
    t = df["t"].to_numpy()
    flux = df["flux"].to_numpy()
    sigma = df["sigma"].to_numpy()

    med = np.median(flux)
    mad = float(np.median(np.abs(flux - med)))
    q75, q25 = np.percentile(flux, [75, 25])
    iqr = float(q75 - q25)
    std = float(np.std(flux))
    skew = float(np.mean(((flux - np.mean(flux)) / max(std, 1e-8)) ** 3))

    if not include_physics:
        return {"std": std, "mad": mad, "iqr": iqr, "skew": skew}

    weights = 1.0 / np.maximum(sigma**2, 1e-8)
    w_mean = float(np.sum(weights * flux) / np.sum(weights))
    z_scores = np.abs(flux - w_mean) / np.maximum(sigma, 1e-8)
    diffs = np.diff(flux)
    eta = float(np.sum(diffs**2) / max(np.sum((flux - np.mean(flux)) ** 2), 1e-12))

    return {
        "w_mean": w_mean,
        "mad": mad,
        "iqr": iqr,
        "skew": skew,
        "eta": eta,
        "max_z": float(np.max(z_scores)),
        "p95_z": float(np.percentile(z_scores, 95)),
        "max_dt": float(np.max(np.diff(t))),
        "ls_power": lomb_scargle_peak_power(t, flux, sigma),
    }


def epistemic_triage(df: pd.DataFrame, anomaly_score: float, threshold: float = -0.02) -> dict:
    """Run basic artifact and noise-stability checks on candidate anomalies."""
    flux = df["flux"].to_numpy()
    sigma = df["sigma"].to_numpy()
    med = np.median(flux)
    z = np.abs(flux - med) / np.maximum(sigma, 1e-8)

    single_epoch_spike = len(np.where(z > 5.0)[0]) == 1
    mid = len(flux) // 2
    step_jump = abs(float(np.median(flux[mid:]) - np.median(flux[:mid]))) > 0.06

    rng = np.random.default_rng(2024)
    n_draws = 60
    stable_hits = sum(
        1
        for _ in range(n_draws)
        if np.max(np.abs((flux + rng.normal(0.0, sigma)) - med) / np.maximum(sigma, 1e-8)) > 5.0
    )
    noise_stable = (stable_hits / n_draws) >= 0.80

    if anomaly_score >= threshold:
        decision = "LOW PRIORITY / BASELINE"
        alt_hyp = "Baseline / Quiet or Minor Variability (Below Anomaly Threshold)"
    elif single_epoch_spike:
        decision = "FLAG: SINGLE-EPOCH ARTIFACT"
        alt_hyp = "Instrumental Outlier (Single-Epoch Cosmic Ray / Hot Pixel)"
    elif step_jump:
        decision = "FLAG: STEP-JUMP ARTIFACT"
        alt_hyp = "Calibration / Zero-Point Offset Between Epochs"
    elif not noise_stable:
        decision = "HOLD: LOW NOISE STABILITY"
        alt_hyp = "Borderline Noise Excursion (Fragile Under Error Bars)"
    else:
        decision = "FOLLOW-UP CANDIDATE"
        alt_hyp = "Persistent Multi-Point / Periodic Astrophysical Signal"

    return {
        "score": round(float(anomaly_score), 4),
        "decision": decision,
        "alt_hypothesis": alt_hyp,
    }


def run_research_pipeline() -> None:
    tracemalloc.start()
    t_start = time.perf_counter()

    train_curves = [
        generate_light_curve(seed=1000 + i, signal_type="none", artifact=None)
        for i in range(160)
    ]

    eval_specs = [
        ("Quiet_1", "none", None, False),
        ("Quiet_2", "none", None, False),
        ("Periodic_Var", "periodic", None, True),
        ("Eclipsing_Bin", "eclipse", None, True),
        ("Stellar_Flare", "flare", None, True),
        ("Microlensing", "microlensing", None, True),
        ("Cosmic_Ray", "none", "cosmic_ray_spike", False),
        ("Zero_Pt_Jump", "none", "zero_point_jump", False),
        ("Baseline_Ramp", "none", "baseline_ramp", False),
    ]
    eval_curves = {
        name: (generate_light_curve(seed=2000 + idx, signal_type=sig, artifact=art), is_true_astro)
        for idx, (name, sig, art, is_true_astro) in enumerate(eval_specs)
    }

    X_train_full = pd.DataFrame([extract_physics_features(c, include_physics=True) for c in train_curves])
    scaler_full = RobustScaler()
    X_train_full_s = scaler_full.fit_transform(X_train_full)

    iso_full = IsolationForest(n_estimators=200, contamination=0.05, random_state=42).fit(X_train_full_s)
    lof_full = LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=True).fit(X_train_full_s)

    X_train_base = pd.DataFrame([extract_physics_features(c, include_physics=False) for c in train_curves])
    scaler_base = RobustScaler()
    X_train_base_s = scaler_base.fit_transform(X_train_base)
    iso_base = IsolationForest(n_estimators=200, contamination=0.05, random_state=42).fit(X_train_base_s)

    records = []
    for name, (curve, is_true_astro) in eval_curves.items():
        f_full = pd.DataFrame([extract_physics_features(curve, include_physics=True)])
        f_base = pd.DataFrame([extract_physics_features(curve, include_physics=False)])

        s_iso_full = float(iso_full.decision_function(scaler_full.transform(f_full))[0])
        s_lof_full = float(lof_full.decision_function(scaler_full.transform(f_full))[0])
        s_iso_base = float(iso_base.decision_function(scaler_base.transform(f_base))[0])

        triage = epistemic_triage(curve, s_iso_full)
        records.append(
            {
                "Target": name,
                "True_Astro": is_true_astro,
                "ISO_Full": round(s_iso_full, 4),
                "LOF_Full": round(s_lof_full, 4),
                "ISO_Ablation": round(s_iso_base, 4),
                "LS_Power": round(float(f_full["ls_power"].iloc[0]), 3),
                "Eta": round(float(f_full["eta"].iloc[0]), 3),
                "Triage": triage["decision"],
                "Alt_Hypothesis": triage["alt_hypothesis"],
            }
        )

    results_df = pd.DataFrame(records)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        f"Light-Curve Anomaly & Triage Pipeline - {RESEARCH_METADATA['researcher']} ({RESEARCH_METADATA['proposal_date']})",
        fontsize=12,
        fontweight="bold",
    )

    flare_df, _ = eval_curves["Stellar_Flare"]
    ax = axes[0, 0]
    ax.errorbar(flare_df["t"], flare_df["flux"], yerr=flare_df["sigma"], fmt="o", markersize=3, alpha=0.75, elinewidth=0.8)
    ax.axvspan(50, 72, color="gray", alpha=0.18, label="Cadence Gap (50-72d)")
    ax.set_title("Injected Stellar Flare (with Gap & Red Noise)")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Normalized Flux")
    ax.legend(loc="upper right", fontsize=8)

    jump_df, _ = eval_curves["Zero_Pt_Jump"]
    ax = axes[0, 1]
    ax.errorbar(jump_df["t"], jump_df["flux"], yerr=jump_df["sigma"], fmt="o", markersize=3, alpha=0.75, elinewidth=0.8, color="tab:orange")
    ax.axvline(75.0, color="crimson", linestyle="--", linewidth=1.2, label="Step Jump (t = 75d)")
    ax.set_title("Instrumental Zero-Point Step Artifact")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Normalized Flux")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1, 0]
    x_idx = np.arange(len(results_df))
    ax.bar(x_idx - 0.18, results_df["ISO_Full"], width=0.36, label="ISO (Physics Features)")
    ax.bar(x_idx + 0.18, results_df["ISO_Ablation"], width=0.36, label="ISO (Ablated Features)")
    ax.axhline(-0.02, color="black", linestyle=":", linewidth=1.1, label="Anomaly Threshold (-0.02)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(results_df["Target"], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Decision Score (<0 = More Anomalous)")
    ax.set_title("Anomaly Scores: Full Physics vs. Ablation")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.barh(results_df["Target"], results_df["LS_Power"], color="teal", alpha=0.8)
    ax.set_xlabel("Lomb-Scargle Peak Power (0-1)")
    ax.set_title("Periodogram Power Across Test Cases")
    ax.tick_params(axis="y", labelsize=8)

    plt.tight_layout()
    plt.savefig("light_curve_research_pipeline.png", dpi=160)
    plt.close(fig)

    elapsed = time.perf_counter() - t_start
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print("=== RESEARCH METADATA ===")
    for k, v in RESEARCH_METADATA.items():
        print(f"{k}: {v}")
    print("\n=== EVALUATION & TRIAGE RESULTS ===")
    print(results_df.to_string(index=False))
    print(f"\nRuntime: {elapsed:.3f}s | Peak Traced Memory: {peak_mem / 1024:.1f} KB")
    print("Saved figure: light_curve_research_pipeline.png")


if __name__ == "__main__":
    run_research_pipeline()