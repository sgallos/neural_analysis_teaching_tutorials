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
  own multitaper machinery), plus a real-EEG example section.
- `multitaper_tutorial_synthetic.ipynb` -- Jupyter notebook, synthetic data
  only, self-installing. Runs with zero local setup in Google Colab:

  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sgallos/neural_analysis_teaching_tutorials/blob/main/multitaper_tutorial_synthetic.ipynb)

  (Colab link assumes this repo lives under the `sgallos` GitHub account --
  update the URL above if it ends up somewhere else.)
