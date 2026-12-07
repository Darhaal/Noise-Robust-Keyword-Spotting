# Notice

This repository is an academic and portfolio project created by Artem Okhten.

The project was developed for coursework at Florida Institute of Technology.

## Data

This project uses the Google Speech Commands dataset, version 0.02.

Warden, P. (2018). Speech Commands: A dataset for limited-vocabulary speech recognition. arXiv preprint arXiv:1804.03209.

The dataset is not included in this repository because it is large (about 2.3 GB). It should be downloaded separately from the original source:

http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz

To rerun the notebook, extract it to `data/speech_commands_v0.02/` next to the notebook. The notebook caches features and trained runs in `artifacts/`, which is not included either.

The dataset is released under the Creative Commons Attribution 4.0 (CC BY 4.0) license. If you use it, please follow its terms and cite the original paper. The log-mel spectrogram examples in the report are computed from clips in this dataset.

## Academic Integrity

This repository is shared for portfolio, learning, and reproducibility purposes.

Please do not submit this project, notebook, code, report, or slides as your own academic work.

## Disclaimer

The models in this project are experimental machine learning models trained on isolated 1-second clips.

They are not production keyword spotting or voice assistant systems and should not be used to control real devices.

Their accuracy and confidence were only tested on the noise types and conditions described in this project.
