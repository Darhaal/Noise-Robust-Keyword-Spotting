# Noise-Robust and Calibrated Keyword Spotting

Deep learning project on spoken command recognition with a residual CNN, and on whether the model's confidence stays honest when the audio gets noisy.

This project was completed at Florida Institute of Technology for MTH 5320 – Deep Learning.

## Repository Description

Deep learning project training a residual CNN on Google Speech Commands (97.1% test accuracy) and comparing temperature scaling, noise-aware training, and deep ensembles for calibration under noise.

## Project Overview

The first part of the project trains a small convolutional network to recognize spoken commands in 1-second audio clips. It is compared with a CRNN, an MLP, and logistic regression.

The second part is the graduate extension. It tests what happens to the model's confidence when the test audio is mixed with noise.

The task has 12 classes:

- 10 commands: yes, no, up, down, left, right, on, off, stop, go
- an `_unknown_` class for the other 25 words
- a `_silence_` class for background sound without speech

The main question is:

When the audio becomes noisy, does the model's confidence drop together with its accuracy, or does the model stay confident and wrong?

## Main Idea

A keyword spotter runs on small devices in noisy places such as kitchens, cars, and streets.

A device can ask the user to repeat a command when the model is unsure. This safeguard works only if low confidence marks the likely errors.

Calibration measured on clean audio says little about calibration in noise. So the test set is mixed with noise at several signal-to-noise ratios (SNR), and accuracy and confidence are measured together.

## Data

The dataset is Google Speech Commands v0.02 (Warden, 2018).

- 105,829 clips of at most 1 second, 16 kHz WAV
- 35 words spoken by 2,618 speakers
- Official validation and test lists, with no speaker in two splits
- 6 background noise recordings of 60 to 95 seconds each
- About 2.3 GB, not included in this repository

Extra copies of exact duplicate clips were removed (1,987 copies), and short clips were zero-padded to 1 second. The `_unknown_` class is sampled to about the size of one command, and `_silence_` clips are cut from the noise recordings. The final splits hold 36,076 training, 4,430 validation, and 4,743 test clips. Each clip becomes a 40 by 101 log-mel spectrogram.

Four noise types are seen in training (dishes, exercise bike, running tap, white noise). Two are held out as unseen noise (a cat recording and pink noise).

## Models

- **ResCNN**, the main model. A residual CNN in the style of res8, with width 32, 4 residual blocks, and 74,988 parameters.
- **CRNN**. Two convolution blocks and a bidirectional GRU. It reuses the ResCNN training settings and was not tuned separately.
- **MLP** baseline on the flattened spectrogram.
- **Logistic regression** on 80 MFCC statistics.

The ResCNN was tuned in 3 groups of controlled one-factor series (26 variants, 62 runs). A change is adopted only if its 3-seed mean beats the base by more than one seed standard deviation.

## Graduate Extension

Every test speech clip is mixed with each of the 6 noise types at SNRs of 20, 10, 5, 0, and -5 dB.

Six methods are compared:

- Clean CNN, uncalibrated
- Clean CNN with temperature scaling on clean validation (the baseline)
- Clean CNN with temperature scaling on noisy validation
- Noise-aware CNN, trained with 80% of speech clips mixed with seen noise, with temperature scaling on clean validation
- Deep ensemble of 5 clean CNNs, with temperature scaling on clean validation
- Deep ensemble of 5 noise-aware CNNs, with temperature scaling on clean validation

## Evaluation

The project measures:

- accuracy, macro-F1, false-accept rate, and false-reject rate
- expected calibration error (ECE), negative log-likelihood, and Brier score
- mean confidence minus accuracy
- risk-coverage curves for selective prediction

Every compared network is trained with 3 seeds. Differences between models are tested with a cluster bootstrap over speakers.

## Main Findings

1. The final ResCNN reaches 97.1% test accuracy on new speakers, with a false-accept rate of 3.4% and a false-reject rate of 0.9%. The CRNN reaches 95.6%, the MLP 84.0%, and logistic regression 58.0%.

2. Tuning raised validation accuracy from 93.1% to 96.6%. Capacity mattered most. The regularization choices each added little, and their gains did not add up.

3. Ablations show that neither the residual connections nor SpecAugment add test accuracy. Without the skip connections, test accuracy is 0.2 points higher.

4. A clean-trained CNN stays confident and wrong under noise. With temperature scaling on clean validation, its clean ECE is 0.007. On the seen noise types at 0 dB, it has 44.9% accuracy at 78.4% mean confidence. At -5 dB, accuracy falls to 19.3% while confidence rises to 85.4%.

5. The errors are confident silence. At -5 dB, the clean CNN labels 97 to 99% of the speech in the exercise bike, running tap, and white noise recordings as `_silence_`.

6. Recalibration and clean ensembles do not fix this. A temperature fitted on noisy validation lowers ECE on seen noise at 0 dB (0.35 to 0.28) but raises it on unseen noise (0.066 to 0.103). An ensemble of 5 clean CNNs is the most accurate model on clean audio (97.5%), but on seen noise at 0 dB it has 41.8% accuracy at 79.3% confidence.

7. Noise-aware training largely restores accuracy and calibration on the tested noise types. At 0 dB it keeps 89.4% accuracy on seen and 87.2% on unseen noise, with ECE of about 0.04 and mean confidence within 2 points of accuracy. The cost is 1.2 points of clean accuracy (95.9% against 97.1%).

8. An ensemble of 5 noise-aware CNNs is the best method at 0 and -5 dB, with ECE 0.033 on seen and 0.041 on unseen noise at 0 dB. The single noise-aware CNN gets most of this benefit at a fifth of the cost.

9. For the noise-aware CNN, accuracy on unseen noise is 2.2 points below seen noise at 0 dB (87.2% against 89.4%). With only 2 unseen recordings, this gap cannot be told apart from differences in difficulty between recordings.

## Files in This Repository

- `MTH5320_Project2.ipynb`: the main notebook with the code, outputs, tables, plots, and written analysis.
- `src/`: the notebook source as seven Python part files (`part1_data.py` to `part7_conclusions.py`). `build.py` joins them in name order into the notebook, and `export_code_tex.py` writes the notebook code to `report/code/notebook_code.tex` for the report appendix.
- `report/`: the LaTeX report. `main.tex` and its `sections/`, `tables/`, `figures/`, and `code/` folders, plus the compiled `MTH5320_Project2_Report.pdf`.
- `presentation/`: the Beamer slides. `slides.tex`, two scripts (`make_fig_slide_confidence.py` and `make_fig_slide_tuning.py`) that draw the slide figures in `figures/` from the report tables, and the compiled `MTH5320_Project2_Slides.pdf`.
- `README.md`: this overview.
- `NOTICE.md`: authorship, data source, and academic integrity notes.
- `LICENSE`: the MIT License.
- `.gitignore`: keeps LaTeX build files, Python caches, and the `data/` and `artifacts/` folders out of the repository.

## How to View the Project

- Report: [report/MTH5320_Project2_Report.pdf](report/MTH5320_Project2_Report.pdf). It is the full write-up, with the notebook code in the appendix.
- Slides: [presentation/MTH5320_Project2_Slides.pdf](presentation/MTH5320_Project2_Slides.pdf).
- Notebook: [MTH5320_Project2.ipynb](MTH5320_Project2.ipynb). Open it directly on GitHub. It contains the code, outputs, tables, plots, and written analysis.

To rerun the notebook locally, first download the dataset (see [Reproducibility Notes](#reproducibility-notes)). Then open the notebook in Jupyter Notebook or JupyterLab and run the cells in order.

To rebuild the PDFs, run pdfLaTeX twice on each source file from inside its folder. The second pass fills in the table of contents, references, and slide numbers.

```
cd report
pdflatex main.tex
pdflatex main.tex
cd ../presentation
pdflatex slides.tex
pdflatex slides.tex
```

This writes `report/main.pdf` and `presentation/slides.pdf`. The two slide figures are drawn from the report tables. After a rerun of the notebook, run the two `make_fig_slide_*.py` scripts before building the slides.

## Reproducibility Notes

This repository is mainly shared as an academic and portfolio project.

The dataset is not included. To rerun the notebook, download Speech Commands v0.02 (Warden, 2018, CC BY 4.0, about 2.3 GB) from http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz and extract it to `data/speech_commands_v0.02/` next to the notebook.

All randomness is seeded. The notebook caches the features in `artifacts/` next to it, and every trained run in `artifacts/runs/` under a hash of its configuration. The `artifacts/` folder is not included either, so a first run trains every model from scratch.

The notebook writes the report tables and figures into `report/tables/` and `report/figures/` next to it. A rerun replaces the versions in this repository.

The notebook uses PyTorch, NumPy, pandas, SciPy, scikit-learn, joblib, and Matplotlib. It was run with Python 3.14 and the CPU build of PyTorch 2.14.

The whole study, 81 training runs, took about 37 hours on a 4-core laptop CPU with 4 runs in parallel.

To change the code, edit the part files in `src/` and run `python src/build.py` to rebuild the notebook. It needs the `nbformat` package. With `--keep-outputs`, it keeps the saved outputs of code cells whose code did not change. Without it, the rebuilt notebook has no outputs.

## Important Notes

This is an academic deep learning project.

The models work on isolated 1-second clips with the word already cut out. They are not a deployed wake-word system.

## Limitations

There are several limitations:

- The study uses one dataset, one language, and 1-second clips. A real keyword spotter runs on a continuous audio stream.
- There are only 6 noise recordings, and the unseen group has only 2 types.
- The `_silence_` class is built from the seen noise types, so seen noise also means noise the model has learned to call silence.
- The SNR uses the power of the whole padded clip, so it is not comparable to studies that measure SNR over speech only.
- Screening used one seed, and the one-standard-deviation adoption rule can admit changes worth nothing.
- The CRNN was not tuned separately, so the comparison holds for these settings only.

## License

This project is licensed under the MIT License.
