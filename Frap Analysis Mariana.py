"""
FRAP Analysis Script — replicates Leica LAS X FRAP output
Outputs: tau (half-time), mobile fraction, immobile fraction, curve fit plot

Usage:
    python frap_analysis.py <path_to_csv>

CSV format expected (LAS X export, UTF-16 LE):
    Row 1: channel header
    Row 2: column labels  (Axis [s], ROI.01 [], ROI.01 [])
    Rows 3+: time, raw_intensity, normalized_intensity

The script handles the UTF-16 LE BOM that LAS X writes.
"""

import sys
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import curve_fit
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD & PARSE
# ─────────────────────────────────────────────────────────────────────────────

def load_lasx_csv(path: str) -> pd.DataFrame:
    """
    Read a LAS X FRAP CSV (UTF-16 LE, BOM-prefixed, space-padded).
    Returns a tidy DataFrame with columns: time, intensity, norm_intensity
    Only rows where both intensity columns are non-empty are kept (post-bleach).
    """
    raw = Path(path).read_bytes()

    # Decode: LAS X writes UTF-16 LE with BOM
    try:
        text = raw.decode("utf-16")
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")

    # Strip internal spaces that LAS X pads between characters
    lines = []
    for line in text.splitlines():
        stripped = "".join(line.split())   # collapse all whitespace
        if stripped:
            lines.append(stripped)

    # Find the data block: skip header rows until we hit numeric content
    data_rows = []
    for line in lines:
        parts = line.split(",")
        try:
            t = float(parts[0])
            # only keep rows that have at least the raw intensity
            if len(parts) >= 2 and parts[1] != "":
                row = [t] + [float(p) if p else np.nan for p in parts[1:]]
                data_rows.append(row)
        except ValueError:
            continue   # header / label row

    df = pd.DataFrame(data_rows, columns=["time", "intensity", "norm_intensity"])
    df = df.dropna(subset=["intensity"]).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  PRE-PROCESSING  (mirror LAS X normalisation)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    """
    Identify pre-bleach / bleach / post-bleach phases.
    Normalise so pre-bleach mean = 1.0 and bleach minimum = 0.0  (double-norm).
    Returns: time_post, frap_norm, t_bleach, prebleach_mean, I0
    """
    # The LAS X file already contains a normalised column — use it when present.
    # Fall back to the raw column normalised by pre-bleach mean.

    # Detect bleach point: largest single-step drop in intensity
    intensity = df["intensity"].values
    diffs = np.diff(intensity)
    bleach_idx = int(np.argmin(diffs)) + 1          # first post-bleach frame

    # Pre-bleach segment
    pre = intensity[:bleach_idx]
    prebleach_mean = pre.mean()

    # Minimum intensity right after bleach (average first 1-3 frames)
    n_avg = min(3, len(intensity) - bleach_idx)
    I0 = intensity[bleach_idx:bleach_idx + n_avg].mean()

    # Post-bleach data
    time_all = df["time"].values
    t_bleach  = time_all[bleach_idx]
    time_post = time_all[bleach_idx:] - t_bleach    # shift so t=0 at bleach

    # Double normalisation: 0 = bleach min, 1 = pre-bleach mean
    frap_raw  = intensity[bleach_idx:]
    if prebleach_mean != I0:
        frap_norm = (frap_raw - I0) / (prebleach_mean - I0)
    else:
        frap_norm = frap_raw / prebleach_mean

    return time_post, frap_norm, t_bleach, prebleach_mean, I0, bleach_idx, df


# ─────────────────────────────────────────────────────────────────────────────
# 3.  CURVE FITTING
# ─────────────────────────────────────────────────────────────────────────────

def single_exp(t, A, tau):
    """F(t) = A * (1 - exp(-t / tau))"""
    return A * (1.0 - np.exp(-t / tau))

def double_exp(t, A1, tau1, A2, tau2):
    """F(t) = A1*(1-exp(-t/tau1)) + A2*(1-exp(-t/tau2))"""
    return A1 * (1.0 - np.exp(-t / tau1)) + A2 * (1.0 - np.exp(-t / tau2))


def fit_frap(time_post, frap_norm):
    """
    Try double-exponential first (as LAS X does); fall back to single.
    Returns best-fit parameters and the model label.
    """
    results = {}

    # ── Single exponential ──────────────────────────────────────────────────
    try:
        p0_s = [frap_norm[-1], time_post[len(time_post)//2]]
        bounds_s = ([0, 0.1], [1.5, 1e5])
        popt_s, pcov_s = curve_fit(
            single_exp, time_post, frap_norm,
            p0=p0_s, bounds=bounds_s, maxfev=10000
        )
        fitted_s = single_exp(time_post, *popt_s)
        ss_res = np.sum((frap_norm - fitted_s) ** 2)
        ss_tot = np.sum((frap_norm - frap_norm.mean()) ** 2)
        r2_s = 1 - ss_res / ss_tot
        results["single"] = dict(popt=popt_s, pcov=pcov_s, r2=r2_s,
                                  fitted=fitted_s, label="Single-exponential")
    except Exception:
        pass

    # ── Double exponential ──────────────────────────────────────────────────
    try:
        A_total = frap_norm[-1]
        p0_d = [A_total * 0.5, 10, A_total * 0.5, 60]
        bounds_d = ([0, 0.1, 0, 0.1], [1.5, 1e4, 1.5, 1e5])
        popt_d, pcov_d = curve_fit(
            double_exp, time_post, frap_norm,
            p0=p0_d, bounds=bounds_d, maxfev=20000
        )
        fitted_d = double_exp(time_post, *popt_d)
        ss_res = np.sum((frap_norm - fitted_d) ** 2)
        ss_tot = np.sum((frap_norm - frap_norm.mean()) ** 2)
        r2_d = 1 - ss_res / ss_tot
        results["double"] = dict(popt=popt_d, pcov=pcov_d, r2=r2_d,
                                  fitted=fitted_d, label="Double-exponential")
    except Exception:
        pass

    # Choose: double-exp wins if R² improvement > 0.005
    if "double" in results and "single" in results:
        if results["double"]["r2"] - results["single"]["r2"] > 0.005:
            best = results["double"]
            best["model"] = "double"
        else:
            best = results["single"]
            best["model"] = "single"
    elif "single" in results:
        best = results["single"]
        best["model"] = "single"
    elif "double" in results:
        best = results["double"]
        best["model"] = "double"
    else:
        raise RuntimeError("Curve fitting failed for both models.")

    return best, results


# ─────────────────────────────────────────────────────────────────────────────
# 4.  BIOPHYSICAL PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

def compute_parameters(best, frap_norm, time_post):
    """
    Extract tau, mobile fraction, immobile fraction from fit.

    t_half is computed numerically as the EXACT time at which the fitted
    recovery curve reaches 50% of its own final plateau (mobile fraction) —
    i.e. solve F(t_half) = 0.5 * A_total directly from the fit function,
    rather than relying on the single-exponential shortcut tau*ln(2)
    (which is invalid for double-exponential fits and any model where the
    curve does not start exactly at 0).
    """
    from scipy.optimize import brentq

    if best["model"] == "single":
        A, tau = best["popt"]
        mobile_frac   = float(np.clip(A, 0, 1))
        immobile_frac = float(np.clip(1 - A, 0, 1))
        tau_eff       = float(tau)
        fit_func = lambda t: single_exp(t, A, tau)
        A_total = A

    else:   # double
        A1, tau1, A2, tau2 = best["popt"]
        A_total = A1 + A2
        mobile_frac   = float(np.clip(A_total, 0, 1))
        immobile_frac = float(np.clip(1 - A_total, 0, 1))
        # Effective tau: amplitude-weighted mean (descriptive only;
        # t_half below is solved numerically, not derived from this)
        tau_eff = float((A1 * tau1 + A2 * tau2) / A_total) if A_total > 0 else 0
        fit_func = lambda t: double_exp(t, A1, tau1, A2, tau2)

    # ── Solve F(t_half) = 0.5 * A_total numerically ─────────────────────────
    target = 0.5 * A_total
    t_max = float(time_post[-1]) * 5   # generous upper bound for the search

    try:
        t_half = float(brentq(lambda t: fit_func(t) - target, 1e-6, t_max))
    except ValueError:
        # Plateau never reaches 50% within search window — fall back to NaN
        t_half = float("nan")

    return dict(
        mobile_fraction=mobile_frac,
        immobile_fraction=immobile_frac,
        tau=tau_eff,
        t_half=t_half,
        r_squared=float(best["r2"])
    )


# ─────────────────────────────────────────────────────────────────────────────
# 5.  PLOT  (LAS X style)
# ─────────────────────────────────────────────────────────────────────────────

COLORS = {
    "data":    "#2196F3",
    "fit":     "#F44336",
    "prebl":   "#4CAF50",
    "mobile":  "#2196F3",
    "immobile":"#F44336",
    "bg":      "#FAFAFA",
}

def make_plot(df, time_post, frap_norm, best, params,
              bleach_idx, out_path):

    fig = plt.figure(figsize=(14, 10), facecolor="white")
    gs  = gridspec.GridSpec(2, 2, figure=fig,
                            left=0.08, right=0.96,
                            top=0.78, bottom=0.07,
                            wspace=0.35, hspace=0.50)

    # ── A: full raw trace ───────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    t_all  = df["time"].values
    i_all  = df["intensity"].values
    ax1.plot(t_all, i_all, color=COLORS["data"], lw=1.2, label="Raw ROI")
    ax1.axvline(t_all[bleach_idx], color="orange", ls="--", lw=1.2,
                label="Bleach event")
    ax1.set_title("Raw Intensity Trace", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Intensity (a.u.)")
    ax1.legend(fontsize=8)
    ax1.set_facecolor(COLORS["bg"])
    ax1.grid(True, alpha=0.3)

    # ── B: normalised FRAP + fit ────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(time_post, frap_norm, s=8, color=COLORS["data"],
                alpha=0.6, label="Normalised data", zorder=3)
    ax2.plot(time_post, best["fitted"], color=COLORS["fit"],
             lw=2, label=f'{best["label"]} fit', zorder=4)

    # Mobile / immobile fraction lines
    mf = params["mobile_fraction"]
    ax2.axhline(mf,  color=COLORS["mobile"],   ls="--", lw=1.2,
                label=f"Mobile = {mf*100:.1f}%")
    ax2.axhline(1.0, color=COLORS["prebl"],    ls=":",  lw=1.2,
                label="Pre-bleach = 1.0")
    ax2.axhline(0.0, color="grey",             ls=":",  lw=0.8)

    # Tau annotation
    tau = params["tau"]
    t_half = params["t_half"]
    y_half = 0.5 * mf
    ax2.axvline(t_half, color="grey", ls=":", lw=1.0, alpha=0.7)
    ax2.annotate(f"τ = {tau:.1f} s\nt½ = {t_half:.1f} s",
                 xy=(t_half, y_half),
                 xytext=(t_half + max(time_post)*0.06, y_half - 0.10),
                 fontsize=8,
                 arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
                 bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", alpha=0.8))

    ax2.set_title("FRAP Recovery Curve & Fit", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Time after bleach (s)")
    ax2.set_ylabel("Normalised Fluorescence")
    ax2.set_ylim(-0.15, 1.25)
    ax2.legend(fontsize=8, loc="lower right")
    ax2.set_facecolor(COLORS["bg"])
    ax2.grid(True, alpha=0.3)

    # ── C: mobile / immobile bar chart ─────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    labels = ["Mobile\nFraction", "Immobile\nFraction"]
    values = [params["mobile_fraction"]*100, params["immobile_fraction"]*100]
    colors = [COLORS["mobile"], COLORS["immobile"]]
    bars = ax3.bar(labels, values, color=colors, width=0.4,
                   edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"{val:.1f}%", ha="center", va="bottom",
                 fontsize=11, fontweight="bold")
    ax3.set_ylim(0, 115)
    ax3.set_ylabel("Fraction (%)")
    ax3.set_title("Mobile / Immobile Fractions", fontsize=10, fontweight="bold")
    ax3.set_facecolor(COLORS["bg"])
    ax3.grid(True, alpha=0.3, axis="y")

    # ── D: residuals ────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    residuals = frap_norm - best["fitted"]
    ax4.scatter(time_post, residuals, s=6, color=COLORS["data"], alpha=0.5)
    ax4.axhline(0, color="black", lw=1)
    ax4.set_title("Fit Residuals", fontsize=10, fontweight="bold")
    ax4.set_xlabel("Time after bleach (s)")
    ax4.set_ylabel("Residual")
    ax4.set_facecolor(COLORS["bg"])
    ax4.grid(True, alpha=0.3)

    # ── Summary text box ────────────────────────────────────────────────────
    model_label = best["label"]
    if best["model"] == "single":
        A, tau_s = best["popt"]
        param_str = f"A = {A:.4f}   τ = {tau_s:.2f} s"
    else:
        A1, tau1, A2, tau2 = best["popt"]
        param_str = (f"A₁={A1:.3f}  τ₁={tau1:.1f} s  |  "
                     f"A₂={A2:.3f}  τ₂={tau2:.1f} s")

    summary = (
        f"Model: {model_label}   R² = {params['r_squared']:.5f}\n"
        f"Fit parameters: {param_str}\n"
        f"τ (effective) = {params['tau']:.2f} s    "
        f"t½ = {params['t_half']:.2f} s    "
        f"Mobile = {params['mobile_fraction']*100:.1f}%    "
        f"Immobile = {params['immobile_fraction']*100:.1f}%"
    )
    fig.text(0.5, 0.86, summary, ha="center", va="top",
             fontsize=9, family="monospace",
             bbox=dict(boxstyle="round", fc="#EEF2FF", ec="#9FA8DA", lw=1))

    fig.suptitle("FRAP Analysis", fontsize=13, fontweight="bold", y=0.97)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  EXPORT RESULTS TABLE
# ─────────────────────────────────────────────────────────────────────────────

def export_results(params, best, out_path):
    lines = [
        "FRAP Analysis Results",
        "=" * 50,
        f"Model              : {best['label']}",
        f"R²                 : {params['r_squared']:.6f}",
        "",
        f"τ (effective)      : {params['tau']:.4f} s",
        f"t½ (half-time)     : {params['t_half']:.4f} s",
        f"Mobile fraction    : {params['mobile_fraction']*100:.2f} %",
        f"Immobile fraction  : {params['immobile_fraction']*100:.2f} %",
        "",
        "Fit parameters:",
    ]
    if best["model"] == "single":
        A, tau = best["popt"]
        perr = np.sqrt(np.diag(best["pcov"]))
        lines += [
            f"  A   = {A:.6f} ± {perr[0]:.6f}",
            f"  τ   = {tau:.4f} ± {perr[1]:.4f} s",
        ]
    else:
        A1, tau1, A2, tau2 = best["popt"]
        perr = np.sqrt(np.diag(best["pcov"]))
        lines += [
            f"  A1  = {A1:.6f} ± {perr[0]:.6f}",
            f"  τ1  = {tau1:.4f} ± {perr[1]:.4f} s",
            f"  A2  = {A2:.6f} ± {perr[2]:.6f}",
            f"  τ2  = {tau2:.4f} ± {perr[3]:.4f} s",
        ]
    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    print(f"Results saved → {out_path}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def analyse(csv_path: str, out_dir: str = "."):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(csv_path).stem

    print(f"\n{'='*55}")
    print(f"  FRAP Analysis — {stem}")
    print(f"{'='*55}")

    df = load_lasx_csv(csv_path)
    print(f"  Loaded {len(df)} data points")

    time_post, frap_norm, t_bleach, prebleach_mean, I0, bleach_idx, df_full = \
        preprocess(df)
    print(f"  Bleach detected at t = {t_bleach:.2f} s  "
          f"(frame index {bleach_idx})")
    print(f"  Pre-bleach mean intensity : {prebleach_mean:.4f}")
    print(f"  Post-bleach min intensity : {I0:.4f}")
    print(f"  Recovery frames           : {len(time_post)}")

    best, all_results = fit_frap(time_post, frap_norm)
    print(f"\n  Best model : {best['label']}  (R² = {best['r2']:.5f})")

    params = compute_parameters(best, frap_norm, time_post)

    print(f"\n  ── Results ───────────────────────────────────")
    print(f"  τ (effective)   = {params['tau']:.2f} s")
    print(f"  t½ (half-time)  = {params['t_half']:.2f} s")
    print(f"  Mobile fraction = {params['mobile_fraction']*100:.1f} %")
    print(f"  Immobile frac.  = {params['immobile_fraction']*100:.1f} %")
    print(f"  R²              = {params['r_squared']:.5f}")

    plot_path   = out_dir / f"{stem}_FRAP_analysis.png"
    result_path = out_dir / f"{stem}_FRAP_results.txt"

    make_plot(df_full, time_post, frap_norm, best, params,
              bleach_idx, str(plot_path))
    txt = export_results(params, best, str(result_path))

    return params, best, str(plot_path), str(result_path)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        csv_file = sys.argv[1]
    else:
        # No path given as an argument (e.g. running via double-click or
        # "Run" button in an IDE) — ask for it interactively instead of
        # crashing with FileNotFoundError.
        csv_file = input("Enter the full path to your FRAP CSV file: ").strip().strip('"')

    if len(sys.argv) > 2:
        out_directory = sys.argv[2]
    else:
        # Default: save results in a "FRAP_results" subfolder next to the CSV
        out_directory = str(Path(csv_file).resolve().parent / "FRAP_results")

    analyse(csv_file, out_directory)