# Neural Analysis Teaching Tutorials

Step-by-step tutorials on spectral analysis methods used in the lab's
EEG/anesthesia work, written for teaching rather than production use.

## Multitaper spectral analysis

Three versions of the same walkthrough (synthetic delta/alpha signal ->
multitaper spectrogram -> whole-segment PSD -> band power over time):

- `multitaper_tutorial_chronux.m` -- MATLAB, using Chronux (`mtspecgramc`,
  `mtspectrumc`).
- `multitaper_tutorial_python.py` -- Python, using the Prerau Lab's
  `multitaper_spectrogram_python.py` (the toolbox built to mirror Chronux's
  own multitaper machinery).
- `multitaper_tutorial_synthetic.ipynb` -- Jupyter notebook, synthetic data
  only, self-installing. Runs with zero local setup in Google Colab:

  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sgallos/neural_analysis_teaching_tutorials/blob/main/multitaper_tutorial_synthetic.ipynb)

All three tutorials use synthetic data only.

## EEG workshop: reading the brain under anesthesia

`eeg_propofol_workshop.ipynb` walks through one volunteer's EEG during propofol
anesthesia: raw signal, spectrogram (with the math), filtering, multitaper
decomposition, band power, and why linear power shows the size of the
anesthetic effect better than decibels.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sgallos/neural_analysis_teaching_tutorials/blob/main/eeg_propofol_workshop.ipynb)

1. Click the badge, then **File -> Save a copy in Drive** so your work is saved.
2. The EEG data is not in this repo and is not public. The notebook's
   "Before you start" cell has a link to request access.
