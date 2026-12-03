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
windowing/stepping across time, so a single call gets you the full
spectrogram directly. It also detrends each window for you
(detrend_opt below), so no custom wrapper is needed.
"""

import numpy as np
import matplotlib.pyplot as plt
from multitaper_spectrogram_python import multitaper_spectrogram

# NumPy 2.0 renamed trapz -> trapezoid; this works either way.
trapz = getattr(np, "trapezoid", np.trapz)

# -----------------------------------------------------------------------
# PART 1: Synthetic data -- delta band (0-40s) + alpha band (20-60s),
# overlapping in the middle third, plus noise.
# -----------------------------------------------------------------------
Fs = 250.0                  # Hz -- a typical EEG sampling rate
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
# way.
