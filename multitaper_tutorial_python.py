"""
=======================================================================
Multitaper spectral analysis in Python: a step-by-step tutorial
=======================================================================
Python translation of multitaper_tutorial_chronux.m, using the Prerau
Lab's multitaper_spectrogram_python.py instead of MNE -- this is the
toolbox that mirrors Chronux's own multitaper machinery (same DPSS
tapers, same time-bandwidth-product / num-tapers parameterization,
same unity-weighted averaging across tapers by default), rather than
a different library's independent reimplementation.

SETUP (one time):
    Clone the toolbox and put the single file next to this script (no
    pip package exists for it):
        git clone https://github.com/preraulab/multitaper_toolbox.git
        cp multitaper_toolbox/python/multitaper_spectrogram_python.py .
    Also: pip install numpy scipy matplotlib

Only multitaper_spectrogram() + plain NumPy/Matplotlib/SciPy are used
below -- no custom multitaper math. The function does its own DPSS
taper generation, FFT/zero-padding, taper averaging, AND its own
windowing/stepping across time -- so unlike the first draft (which
needed a manual sliding-window loop around a whole-segment-only PSD
function), here a single call gets you the full spectrogram directly.
It also detrends each window for you (window_params below), which is
exactly what your peds_cp mtspecgramc_detrend.m custom wrapper was
doing by hand around Chronux -- this toolbox needs no such wrapper.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from multitaper_spectrogram_python import multitaper_spectrogram

# NumPy 2.0 renamed trapz -> trapezoid; this works either way.
trapz = getattr(np, "trapezoid", np.trapz)

# -----------------------------------------------------------------------
# PART 1: Synthetic data -- delta band (0-40s) + alpha band (20-60s),
# overlapping in the middle third, plus noise.
# -----------------------------------------------------------------------
Fs = 250.0                  # Hz -- matches the real EEG data used below
T = 60.0                    # total duration, seconds
t = np.arange(0, T, 1 / Fs)

delta_freq = 2.0             # Hz, inside the delta band [1, 4]
alpha_freq = 10.0            # Hz, inside the alpha band [8, 12]

# Time-varying amplitude envelopes: delta present for the first 40s,
# alpha present for the last 40s -- they overlap 20-40s. This is the
# whole reason to use a spectrogram instead of a single whole-segment
# PSD (see Part 3): a plain PSD cannot show you that these two bands
# occurred at different times.
delta_env = np.where(t < 40, 3.0, 0.0)
alpha_env = np.where(t >= 20, 3.0, 0.0)

noise_amp = 0.5
rng = np.random.default_rng(0)

x_synth = (delta_env * np.sin(2 * np.pi * delta_freq * t) +
           alpha_env * np.sin(2 * np.pi * alpha_freq * t) +
           noise_amp * rng.standard_normal(t.shape))

plt.figure(figsize=(9, 3))
plt.plot(t, x_synth, "k")
plt.xlabel("Time (s)"); plt.ylabel("Amplitude")
plt.title("Synthetic raw signal: delta only (0-20s), both (20-40s), alpha only (40-60s)")
plt.tight_layout()
plt.show()

# -----------------------------------------------------------------------
# PART 2: Multitaper SPECTROGRAM of the synthetic signal
# -----------------------------------------------------------------------
NW = 3                # time-half-bandwidth product -- same as Chronux's
                       # params.tapers=[TW K]; TW=3 here.
K = 2 * NW - 1         # K ~= 2*NW-1 = 5 tapers, same as params.tapers=[3 5]

mt_spectrogram, stimes, sfreqs = multitaper_spectrogram(
    x_synth, Fs,
    frequency_range=[0, 30],
    time_bandwidth=NW,
    num_tapers=K,
    window_params=[4, 1],       # [window, step] in seconds -- same as movingwin
    weighting="unity",          # equal-weighted average across tapers,
                                 # matches Chronux's (non-adaptive) default
    detrend_opt="linear",
    plot_on=True, clim_scale=True, verbose=False)
plt.title("Multitaper spectrogram (synthetic): delta fades out, alpha fades in")
plt.show()

# mt_spectrogram is returned as LINEAR power, shape (n_freq, n_time) --
# note this is the opposite axis order from the MATLAB S_spec (time x
# freq), so band-power integration below sums over axis=0, not axis=1.

# -----------------------------------------------------------------------
# PART 3: Multitaper PSD of the WHOLE segment
# Same function, but with window_params = [T, T] -- one window spanning
# the entire signal, so it collapses to a single-column "spectrogram,"
# i.e. exactly what mtspectrumc is: mtspecgramc with one window. You'll
# see both a ~2 Hz peak and a ~10 Hz peak, but you can no longer tell
# they occurred at different times.
# -----------------------------------------------------------------------
mt_psd, _, f_psd = multitaper_spectrogram(
    x_synth, Fs,
    frequency_range=[0, 30],
    time_bandwidth=NW,
    num_tapers=K,
    window_params=[T, T],
    weighting="unity",
    detrend_opt="linear",
    plot_on=False, verbose=False)

S_psd_dB = 10 * np.log10(mt_psd[:, 0])   # single time column -> 1D PSD

plt.figure(figsize=(9, 3))
plt.plot(f_psd, S_psd_dB, "k", linewidth=1.5)
plt.xlabel("Frequency (Hz)"); plt.ylabel("Power (dB)")
plt.title("Multitaper PSD (synthetic, whole 60s segment) -- both peaks visible, no timing info")
plt.tight_layout()
plt.show()

# -----------------------------------------------------------------------
# PART 4: Extract alpha and delta power FROM THE SPECTROGRAM, over
# time. Band power = integrate LINEAR power over the band, THEN
# convert to dB -- never average dB values across frequency first.
# mt_spectrogram is already linear power, so no back-conversion needed.
# -----------------------------------------------------------------------
delta_band = (1.0, 4.0)      # Hz -- matches the band edges used elsewhere in your project
alpha_band = (8.0, 12.0)     # Hz

delta_mask = (sfreqs >= delta_band[0]) & (sfreqs <= delta_band[1])
alpha_mask = (sfreqs >= alpha_band[0]) & (sfreqs <= alpha_band[1])

delta_power_dB = 10 * np.log10(trapz(mt_spectrogram[delta_mask, :], sfreqs[delta_mask], axis=0))
alpha_power_dB = 10 * np.log10(trapz(mt_spectrogram[alpha_mask, :], sfreqs[alpha_mask], axis=0))

plt.figure(figsize=(9, 4))
plt.plot(stimes, delta_power_dB, "b-", linewidth=2, label="Delta (1-4 Hz)")
plt.plot(stimes, alpha_power_dB, "r-", linewidth=2, label="Alpha (8-12 Hz)")
plt.xlabel("Time (s)"); plt.ylabel("Band power (dB)")
plt.legend(loc="best")
plt.title("Band power over time (synthetic): delta drops, alpha rises")
plt.tight_layout()
plt.show()

# Note on "filtering": this extracts band power by masking frequency
# rows in the already-computed multitaper spectrogram -- it is NOT the
# same as time-domain bandpass filtering (e.g. scipy.signal.butter +
# Hilbert envelope), which estimates instantaneous power a different
# way. If that's actually what you meant by "filter," say so and I'll
# add that version too.

# =========================================================================
# PART 5: Same three steps, now on one of your own real EEG recordings
# =========================================================================
# eeganes15_laplac250_ch36.mat, from your peds_cp propofol dataset --
# single-channel, Laplacian-referenced, Fs = 250 Hz, continuous
# recording spanning induction, maintenance, and emergence.

data_file = "/Users/gallo/Documents/peds_cp/data/processed/spectrogram/eeganes15_laplac250_ch36.mat"
loaded = loadmat(data_file, variable_names=["eegdata"])
x_real = np.asarray(loaded["eegdata"]).squeeze().astype(float)
Fs_real = 250.0

# Full recording is ~2.7 hours -- take the first 20 minutes so this runs
# quickly. Change or remove this line to analyze the whole trace. (The
# same .mat file also has DRUG/eonofftimes fields if you want to grab a
# specific anesthesia stage -- e.g. maintenance, where propofol tends to
# produce a strong frontal alpha peak -- instead of just the first chunk.)
segment_minutes = 20
x_real = x_real[: int(min(len(x_real), segment_minutes * 60 * Fs_real))]

t_real = np.arange(len(x_real)) / Fs_real
plt.figure(figsize=(9, 3))
plt.plot(t_real / 60, x_real, "k")
plt.xlabel("Time (min)"); plt.ylabel("Amplitude")
plt.title("Real EEG trace (eeganes15, first 20 min)")
plt.tight_layout()
plt.show()

# --- Spectrogram ---
mt_real, stimes_real, freqs_real = multitaper_spectrogram(
    x_real, Fs_real,
    frequency_range=[0, 30],
    time_bandwidth=NW,
    num_tapers=K,
    window_params=[10, 2],      # matches what scr_readEEG_propofolstudy.m
                                 # already uses for this same dataset
    weighting="unity",
    detrend_opt="linear",
    plot_on=True, clim_scale=True, verbose=False)
plt.title("Multitaper spectrogram (real EEG, eeganes15)")
plt.show()

# --- Whole-segment PSD ---
real_duration_sec = len(x_real) / Fs_real
mt_real_psd, _, f_real_psd = multitaper_spectrogram(
    x_real, Fs_real,
    frequency_range=[0, 30],
    time_bandwidth=NW,
    num_tapers=K,
    window_params=[real_duration_sec, real_duration_sec],
    weighting="unity",
    detrend_opt="linear",
    plot_on=False, verbose=False)

plt.figure(figsize=(9, 3))
plt.plot(f_real_psd, 10 * np.log10(mt_real_psd[:, 0]), "k", linewidth=1.5)
plt.xlabel("Frequency (Hz)"); plt.ylabel("Power (dB)")
plt.title("Multitaper PSD (real EEG, whole 20-min segment)")
plt.tight_layout()
plt.show()

# --- Alpha/delta band power over time ---
delta_mask_real = (freqs_real >= delta_band[0]) & (freqs_real <= delta_band[1])
alpha_mask_real = (freqs_real >= alpha_band[0]) & (freqs_real <= alpha_band[1])

delta_power_real_dB = 10 * np.log10(trapz(mt_real[delta_mask_real, :], freqs_real[delta_mask_real], axis=0))
alpha_power_real_dB = 10 * np.log10(trapz(mt_real[alpha_mask_real, :], freqs_real[alpha_mask_real], axis=0))

plt.figure(figsize=(9, 4))
plt.plot(stimes_real / 60, delta_power_real_dB, "b-", linewidth=2, label="Delta (1-4 Hz)")
plt.plot(stimes_real / 60, alpha_power_real_dB, "r-", linewidth=2, label="Alpha (8-12 Hz)")
plt.xlabel("Time (min)"); plt.ylabel("Band power (dB)")
plt.legend(loc="best")
plt.title("Band power over time (real EEG, eeganes15)")
plt.tight_layout()
plt.show()
