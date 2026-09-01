%% =====================================================================
%  Multitaper spectral analysis with Chronux: a step-by-step tutorial
%  =====================================================================
%  Goal, in order:
%    1) Build synthetic data with a KNOWN delta component and a KNOWN
%       alpha component (so we know the "right answer" before touching
%       real EEG).
%    2) Run a multitaper SPECTROGRAM on the raw signal (mtspecgramc) --
%       time-resolved.
%    3) Run a multitaper PSD on the whole segment (mtspectrumc) --
%       NOT time-resolved, one averaged estimate.
%    4) Extract and plot alpha/delta band power over time from the
%       spectrogram.
%    5) Repeat steps 2-4 on one of your own real EEG recordings
%       (eeganes15, from peds_cp).
%
%  Only Chronux functions (mtspecgramc, mtspectrumc) plus plain MATLAB
%  are used -- no custom wrapper functions -- so every step stays
%  visible and inspectable.
%
%  If Chronux isn't already on your MATLAB path, point this at your
%  local copy (Chronux is organized into many subfolders, so genpath
%  is required):
% addpath(genpath('/path/to/chronux_2_12'));

close all; clear; clc;

%% -------------------------------------------------------------------
%  PART 1: Synthetic data -- delta band (0-40s) + alpha band (20-60s),
%  overlapping in the middle third, plus noise.
%  -------------------------------------------------------------------
Fs = 250;                  % Hz -- matches the real EEG data used below
T  = 60;                   % total duration, seconds
t  = (0:1/Fs:T-1/Fs)';     % time vector, column

deltaFreq = 2;              % Hz, inside the delta band [1 4]
alphaFreq = 10;             % Hz, inside the alpha band [8 12]

% Time-varying amplitude envelopes: delta present for the first 40s,
% alpha present for the last 40s -- they overlap 20-40s. This is the
% whole reason to use a spectrogram instead of a single whole-segment
% PSD (see Part 3): a plain PSD cannot show you that these two bands
% occurred at different times.
deltaEnv = zeros(size(t));
deltaEnv(t < 40) = 3;

alphaEnv = zeros(size(t));
alphaEnv(t >= 20) = 3;

noiseAmp = 0.5;

x_synth = deltaEnv .* sin(2*pi*deltaFreq*t) + ...
          alphaEnv .* sin(2*pi*alphaFreq*t) + ...
          noiseAmp * randn(size(t));

figure('Color', 'w');
plot(t, x_synth, 'k');
xlabel('Time (s)'); ylabel('Amplitude');
title('Synthetic raw signal: delta only (0-20s), both (20-40s), alpha only (40-60s)');

%% -------------------------------------------------------------------
%  PART 2: Multitaper SPECTROGRAM of the synthetic signal (mtspecgramc)
%  -------------------------------------------------------------------
params.Fs     = Fs;
params.tapers = [3 5];     % [TW K]: TW=3, K=5 tapers (K = 2*TW-1)
params.fpass  = [0 30];
params.pad    = 0;
params.err    = 0;

movingwin = [4 1];         % [window step] in seconds

[S_spec, t_spec, f_spec] = mtspecgramc(x_synth, movingwin, params);
S_spec_dB = 10*log10(S_spec);   % time bins x freq bins

figure('Color', 'w');
imagesc(t_spec, f_spec, S_spec_dB'); axis xy;
colormap('jet'); c = colorbar; ylabel(c, 'Power (dB)');
xlabel('Time (s)'); ylabel('Frequency (Hz)');
title('Multitaper spectrogram (synthetic): delta fades out, alpha fades in');

%% -------------------------------------------------------------------
%  PART 3: Multitaper PSD of the WHOLE segment (mtspectrumc)
%  This collapses time entirely -- you'll see both a ~2 Hz peak and a
%  ~10 Hz peak, but you can no longer tell they occurred at different
%  times. PSD = one averaged spectral estimate over the whole window;
%  spectrogram = many PSDs, one per short window, stitched across time.
%  -------------------------------------------------------------------
[S_psd, f_psd] = mtspectrumc(x_synth, params);
S_psd_dB = 10*log10(S_psd);

figure('Color', 'w');
plot(f_psd, S_psd_dB, 'k', 'LineWidth', 1.5);
xlabel('Frequency (Hz)'); ylabel('Power (dB)');
title('Multitaper PSD (synthetic, whole 60s segment) -- both peaks visible, no timing info');

%% -------------------------------------------------------------------
%  PART 4: Extract alpha and delta power FROM THE SPECTROGRAM, over
%  time. Band power = integrate LINEAR power over the band, THEN
%  convert to dB -- never average dB values across frequency first.
%  -------------------------------------------------------------------
deltaBand = [1 4];     % Hz -- matches the band edges used elsewhere in your project
alphaBand = [8 12];    % Hz

deltaMask = f_spec >= deltaBand(1) & f_spec <= deltaBand(2);
alphaMask = f_spec >= alphaBand(1) & f_spec <= alphaBand(2);

nT = numel(t_spec);
deltaPower_dB = nan(nT, 1);
alphaPower_dB = nan(nT, 1);
for i = 1:nT
    deltaPower_dB(i) = 10*log10(trapz(f_spec(deltaMask), S_spec(i, deltaMask)));
    alphaPower_dB(i) = 10*log10(trapz(f_spec(alphaMask), S_spec(i, alphaMask)));
end

figure('Color', 'w'); hold on;
plot(t_spec, deltaPower_dB, 'b-', 'LineWidth', 2);
plot(t_spec, alphaPower_dB, 'r-', 'LineWidth', 2);
xlabel('Time (s)'); ylabel('Band power (dB)');
legend('Delta (1-4 Hz)', 'Alpha (8-12 Hz)', 'Location', 'best');
title('Band power over time (synthetic): delta drops, alpha rises');

% Note on "filtering": this extracts band power by masking frequency
% bins in the already-computed multitaper spectrum -- it is NOT the
% same as time-domain bandpass filtering (e.g. bandpass() + Hilbert
% envelope), which estimates instantaneous power a different way. If
% that's actually what you meant by "filter," say so and I'll add that
% version too.

%% =====================================================================
%  PART 5: Same three steps, now on one of your own real EEG recordings
%  =====================================================================
% eeganes15_laplac250_ch36.mat, from your peds_cp propofol dataset --
% single-channel, Laplacian-referenced, Fs = 250 Hz, continuous
% recording spanning induction, maintenance, and emergence.

dataDir  = '/Users/gallo/Documents/peds_cp/data/processed/spectrogram';
dataFile = fullfile(dataDir, 'eeganes15_laplac250_ch36.mat');

loaded  = load(dataFile, 'eegdata');
x_real  = loaded.eegdata(:);
Fs_real = 250;

% Full recording is ~2.7 hours -- take the first 20 minutes so this runs
% quickly. Change or remove this line to analyze the whole trace. (The
% same .mat file also has DRUG/eonofftimes fields if you want to grab a
% specific anesthesia stage -- e.g. maintenance, where propofol tends to
% produce a strong frontal alpha peak -- instead of just the first chunk.)
segmentMinutes = 20;
x_real = x_real(1 : min(numel(x_real), segmentMinutes*60*Fs_real));

t_real = (0:numel(x_real)-1)' / Fs_real;
figure('Color', 'w');
plot(t_real/60, x_real, 'k');
xlabel('Time (min)'); ylabel('Amplitude');
title('Real EEG trace (eeganes15, first 20 min)');

% --- Spectrogram ---
params_real = params;                % reuse Fs/fpass/tapers from Part 2
movingwin_real = [10 2];             % 10s window / 2s step -- matches what
                                      % scr_readEEG_propofolstudy.m already
                                      % uses for this same dataset

[S_real, t_real_spec, f_real] = mtspecgramc(x_real, movingwin_real, params_real);
S_real_dB = 10*log10(S_real);

figure('Color', 'w');
imagesc(t_real_spec/60, f_real, S_real_dB'); axis xy;
colormap('jet'); c = colorbar; ylabel(c, 'Power (dB)');
xlabel('Time (min)'); ylabel('Frequency (Hz)');
title('Multitaper spectrogram (real EEG, eeganes15)');

% --- Whole-segment PSD ---
[S_real_psd, f_real_psd] = mtspectrumc(x_real, params_real);

figure('Color', 'w');
plot(f_real_psd, 10*log10(S_real_psd), 'k', 'LineWidth', 1.5);
xlabel('Frequency (Hz)'); ylabel('Power (dB)');
title('Multitaper PSD (real EEG, whole 20-min segment)');

% --- Alpha/delta band power over time ---
deltaMask_real = f_real >= deltaBand(1) & f_real <= deltaBand(2);
alphaMask_real = f_real >= alphaBand(1) & f_real <= alphaBand(2);

nT_real = numel(t_real_spec);
deltaPower_real_dB = nan(nT_real, 1);
alphaPower_real_dB = nan(nT_real, 1);
for i = 1:nT_real
    deltaPower_real_dB(i) = 10*log10(trapz(f_real(deltaMask_real), S_real(i, deltaMask_real)));
    alphaPower_real_dB(i) = 10*log10(trapz(f_real(alphaMask_real), S_real(i, alphaMask_real)));
end

figure('Color', 'w'); hold on;
plot(t_real_spec/60, deltaPower_real_dB, 'b-', 'LineWidth', 2);
plot(t_real_spec/60, alphaPower_real_dB, 'r-', 'LineWidth', 2);
xlabel('Time (min)'); ylabel('Band power (dB)');
legend('Delta (1-4 Hz)', 'Alpha (8-12 Hz)', 'Location', 'best');
title('Band power over time (real EEG, eeganes15)');
