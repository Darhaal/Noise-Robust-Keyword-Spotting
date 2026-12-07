# %% [markdown]
# # Noise-Robust and Calibrated Keyword Spotting
#
# **Artem Okhten** · MTH 5320 Project 2 · Fall 2026
#
# This notebook trains convolutional networks to recognize spoken commands in 1-second recordings from the
# *Speech Commands* dataset (Warden, 2018). The task is 12-class classification: the 10 command words
# *yes, no, up, down, left, right, on, off, stop, go*, an `_unknown_` class for the other 25 words, and a
# `_silence_` class for background sound without speech. The input is a 40 × 101 log-mel spectrogram.
#
# **Graduate extension.** When the audio becomes noisy, does the model's confidence drop together with its
# accuracy, or does the model stay confident and wrong? Section 10 compares a clean-trained CNN with
# temperature scaling, noise-aware training, and a deep ensemble at signal-to-noise ratios from clean audio
# to −5 dB, for noise types seen and unseen in training.
#
# **Outline**
# 1. Setup
# 2. Data audit
# 3. Data preparation: 12-class task, split, silence clips, log-mel features
# 4. Models, training loop and evaluation metrics
# 5. Baselines
# 6. Training cost and a smoke test
# 7. Controlled tuning
# 8. Architecture comparison and ablations
# 9. Final test evaluation
# 10. Graduate extension: does the confidence stay honest under noise?
# 11. Conclusions
# 12. Limitations, unsuccessful approaches, and future work

# %% [markdown]
# **How to run.**
# 1. Download Speech Commands v0.02 (Warden, 2018) from
#    http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz (about 2.3 GB) and extract it to
#    `data/speech_commands_v0.02/` next to this notebook.
# 2. Software used: Python 3.14, PyTorch 2.14 (CPU build), NumPy 2.5, pandas 3.0, SciPy 1.18, Matplotlib 3.11.
# 3. Run all cells from the top. Features and every trained run are cached in `artifacts/` under a hash of the
#    configuration, so a second execution only reloads them. From scratch, the 81 training runs took about 37 hours
#    on a laptop CPU with 4 runs in parallel. Tables and figures for the report are written to `report/`.

# %% [markdown]
# ## 1. Setup
#
# All randomness is seeded. Model runs use the seeds {17, 42, 123}. The sampling of the `_unknown_` and
# `_silence_` clips uses a separate fixed seed, so every model sees exactly the same data. Trained runs are
# cached in `artifacts/runs/` under a hash of their configuration, so re-running the notebook reuses them.

# %%
import hashlib
import json
import math
import time
import wave
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from scipy.fft import dct
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path.cwd()                                   # the notebook lives in "Project 2/"
DATA_DIR = ROOT / "data" / "speech_commands_v0.02"  # extracted speech_commands_v0.02.tar.gz
ART = ROOT / "artifacts"                            # caches: audit table, features, trained runs
RUNS = ART / "runs"
RUNS.mkdir(parents=True, exist_ok=True)

SR = 16000                                          # every clip is 16 kHz, mono, 16-bit
COMMANDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
UNKNOWN, SILENCE = "_unknown_", "_silence_"
CLASSES = COMMANDS + [UNKNOWN, SILENCE]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
SPLITS = ["train", "val", "test"]

SEEDS = [17, 42, 123]                               # model seeds
DATA_SEED = 2026                                    # seed for unknown/silence sampling
N_JOBS = 4                                          # parallel training processes (4 physical cores)
torch.set_num_threads(4)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})

REPORT = ROOT / "report"                            # the LaTeX report reads its figures and tables from here
(REPORT / "figures").mkdir(parents=True, exist_ok=True)
(REPORT / "tables").mkdir(parents=True, exist_ok=True)


def show(name):
    """Save the current figure as a vector PDF for the report, then display it."""
    plt.savefig(REPORT / "figures" / f"{name}.pdf", bbox_inches="tight")
    plt.show()


def save_table(df, name, digits=4, index=True):
    """Write a table for the report (LaTeX booktabs) and return it unchanged, so a cell can still display it."""
    df.to_latex(REPORT / "tables" / f"{name}.tex", float_format=f"%.{digits}f", escape=True, na_rep="",
                index=index)
    return df


print("torch", torch.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
print("data folder found:", DATA_DIR.exists())

# %% [markdown]
# ## 2. Data audit
#
# The dataset comes as one folder of WAV files per word, two text files that list the validation and test
# clips, and a `_background_noise_` folder with six long noise recordings. File names have the form
# `<speaker>_nohash_<n>.wav`, so the speaker of every clip is known.
#
# The scan below reads every clip once and records its split, speaker, length, peak amplitude, RMS level and an
# MD5 hash of the audio samples (to find exact duplicates). The table is cached in `artifacts/audit_files.csv`.

# %%
def read_wav(path):
    """Read a 16 kHz mono 16-bit WAV file as an int16 array (fails loudly on any other format)."""
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == SR and wf.getnchannels() == 1 and wf.getsampwidth() == 2, path
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)


def scan_dataset(root):
    """One row per speech clip with its split (from the official lists), speaker and audio statistics."""
    val = set((root / "validation_list.txt").read_text().split())
    test = set((root / "testing_list.txt").read_text().split())
    rows = []
    for wdir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for f in sorted(wdir.glob("*.wav")):
            rel = f"{wdir.name}/{f.name}"
            x = read_wav(f)
            x32 = x.astype(np.int32)
            rows.append({
                "word": wdir.name, "path": rel,
                "split": "test" if rel in test else "val" if rel in val else "train",
                "speaker": f.name.split("_nohash_")[0],
                "n_samples": len(x),
                "peak": int(np.abs(x32).max()) if len(x) else 0,
                "rms": float(np.sqrt(np.mean(x32.astype(np.float64) ** 2))) if len(x) else 0.0,
                "md5": hashlib.md5(x.tobytes()).hexdigest(),
            })
    return pd.DataFrame(rows)


AUDIT_CSV = ART / "audit_files.csv"
if AUDIT_CSV.exists():
    files = pd.read_csv(AUDIT_CSV)
else:
    t0 = time.time()
    files = scan_dataset(DATA_DIR)
    files.to_csv(AUDIT_CSV, index=False)
    print(f"scanned {len(files):,} clips in {time.time() - t0:.0f} s")
files.head()

# %%
spk = {s: set(files.loc[files.split == s, "speaker"]) for s in SPLITS}
cmd = files.word.isin(COMMANDS)
dup_groups = files[files.duplicated("md5", keep=False)].groupby("md5")
cross_split_dups = sum(g.split.nunique() > 1 for _, g in dup_groups)

audit = pd.Series({
    "clips": len(files),
    "words": files.word.nunique(),
    "speakers": files.speaker.nunique(),
    "command-word clips": int(cmd.sum()),
    "clips per command word (min-max)": f"{files[cmd].word.value_counts().min():,}-"
                                        f"{files[cmd].word.value_counts().max():,}",
    "train / val / test clips": " / ".join(f"{(files.split == s).sum():,}" for s in SPLITS),
    "train / val / test speakers": " / ".join(f"{len(spk[s]):,}" for s in SPLITS),
    "speakers shared by two splits": len(spk["train"] & spk["val"]) + len(spk["train"] & spk["test"])
                                     + len(spk["val"] & spk["test"]),
    "clips shorter than 1 s": int((files.n_samples < SR).sum()),
    "shortest clip (s)": round(files.n_samples.min() / SR, 3),
    "longest clip (s)": round(files.n_samples.max() / SR, 3),
    "clips reaching the 16-bit limit": int((files.peak >= 32767).sum()),
    "near-silent clips (peak < 300)": int((files.peak < 300).sum()),
    "exact-duplicate audio groups": dup_groups.ngroups,
    "clips in duplicate groups": int(files.duplicated("md5", keep=False).sum()),
    "duplicate groups spanning two words": int(sum(g.word.nunique() > 1 for _, g in dup_groups)),
    "duplicate groups spanning two speakers": int(sum(g.speaker.nunique() > 1 for _, g in dup_groups)),
    "duplicate groups spanning two splits": int(cross_split_dups),
    "max clips by one speaker": int(files.speaker.value_counts().max()),
})
save_table(audit.to_frame("value"), "tab_audit")

# %% [markdown]
# **What the audit shows.**
#
# * The official lists assign every speaker to exactly one split, so validation and test accuracy measure
#   performance on new voices.
# * About one clip in ten is shorter than 1 second. These clips are zero-padded on both sides to 16,000 samples.
# * A few percent of the clips touch the 16-bit limit. Most of them are short clipping peaks in otherwise normal
#   recordings, so they are kept. The flag is reported, not used as a filter.
# * The near-silent clips are so few that they do not matter for training. They stay in the data.
# * The exact duplicates are repeated saves of one recording: every group has a single word, a single speaker and
#   a single split, so they carry no label conflicts and no leakage between splits. They would still count the
#   same recording several times in training and evaluation, so Section 3 keeps one copy of each.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
counts = files.groupby(["word", "split"]).size().unstack()[SPLITS]
counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
bottom = np.zeros(len(counts))
for s, color in zip(SPLITS, ["#4C72B0", "#DD8452", "#55A868"]):
    axes[0].bar(counts.index, counts[s], bottom=bottom, color=color, label=s)
    bottom += counts[s].to_numpy()
for lbl in axes[0].get_xticklabels():
    lbl.set_fontweight("bold" if lbl.get_text() in COMMANDS else "normal")
axes[0].tick_params(axis="x", rotation=90, labelsize=8)
axes[0].set(title="Clips per word (command words in bold)", ylabel="clips")
axes[0].legend()
axes[1].hist(files.n_samples / SR, bins=60, color="#4C72B0")
axes[1].set(title="Clip length", xlabel="seconds", ylabel="clips", yscale="log")
axes[2].hist(files.peak, bins=60, color="#4C72B0")
axes[2].set(title="Peak amplitude", xlabel="|sample| (16-bit)", ylabel="clips", yscale="log")
plt.tight_layout()
show("fig_audit")

# %% [markdown]
# ### Background noise
#
# The six noise recordings last 60 to 95 seconds each. They are used twice: to build the `_silence_` class and,
# in the graduate extension, to corrupt speech at a chosen signal-to-noise ratio. Each recording is split **in
# time**: the first 60% for training, the next 20% for validation and the last 20% for testing, so no stretch of
# noise appears in two splits.
#
# Four noise types are *seen* (used for `_silence_` clips and for noise-aware training). Two are held out
# completely as *unseen* noise for the extension: `dude_miaowing` (a cat, non-stationary and harmonic) and
# `pink_noise` (stationary, but with a different spectrum from white noise). The choice is fixed before any model
# is trained.

# %%
NOISE_DIR = DATA_DIR / "_background_noise_"
SEEN_NOISE = ["doing_the_dishes", "exercise_bike", "running_tap", "white_noise"]
UNSEEN_NOISE = ["dude_miaowing", "pink_noise"]
noise = {p.stem: read_wav(p) for p in sorted(NOISE_DIR.glob("*.wav"))}
assert set(noise) == set(SEEN_NOISE + UNSEEN_NOISE)


def split_in_time(x, fractions=(0.6, 0.2, 0.2)):
    """Cut one noise recording into consecutive train / val / test segments."""
    a = int(len(x) * fractions[0])
    b = int(len(x) * (fractions[0] + fractions[1]))
    return {"train": x[:a], "val": x[a:b], "test": x[b:]}


noise_split = {name: split_in_time(x) for name, x in noise.items()}
save_table(pd.DataFrame({name: {"seconds": len(x) / SR,
                     "RMS (16-bit)": round(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 1),
                     "role": "seen" if name in SEEN_NOISE else "unseen",
                     **{f"{s} s": round(len(noise_split[name][s]) / SR, 1) for s in SPLITS}}
              for name, x in noise.items()}).T, "tab_noise", digits=1)

# %% [markdown]
# ## 3. Data preparation
#
# **The 12-class task.** The 10 command words keep their own labels. The other 25 words form a pool for the
# `_unknown_` class, and each split samples as many `_unknown_` clips as the average command word has in that
# split, so `_unknown_` is about as frequent as one command. The `_silence_` class gets the same number of clips,
# cut from the seen noise recordings of the same split at a random volume (gain drawn uniformly from 0 to 1, so
# some clips are close to digital silence). All sampling uses `DATA_SEED`.
#
# **Duplicates.** Only one copy of each exact-duplicate recording is kept (Section 2 showed that all copies share
# the word, speaker and split).
#
# **Padding.** Clips shorter than 1 second are zero-padded symmetrically to 16,000 samples. No clip is longer.

# %%
def drop_exact_duplicates(df):
    """Keep one copy of every exact-duplicate recording (training copy first, if a group ever spanned splits)."""
    order = df.split.map({"train": 0, "val": 1, "test": 2})
    keep = df.assign(_o=order).sort_values("_o").drop_duplicates("md5", keep="first").drop(columns="_o")
    return keep.sort_index()


def select_split(df, split, rng):
    """Command clips plus a sample of unknown clips for one split (silence is added separately)."""
    d = df[df.split == split]
    cmd_clips = d[d.word.isin(COMMANDS)].assign(label=lambda t: t.word)
    n_per_class = int(round(len(cmd_clips) / len(COMMANDS)))
    pool = d[~d.word.isin(COMMANDS)]
    unk = pool.sample(n=n_per_class, random_state=int(rng.integers(2**31))).assign(label=UNKNOWN)
    return pd.concat([cmd_clips, unk]), n_per_class


def pad_to_1s(x):
    """Zero-pad (symmetrically) or centre-crop a clip to exactly SR samples."""
    if len(x) >= SR:
        start = (len(x) - SR) // 2
        return x[start:start + SR]
    left = (SR - len(x)) // 2
    return np.pad(x, (left, SR - len(x) - left))


def silence_clips(split, n, rng, noise_names=SEEN_NOISE):
    """n one-second crops of the given noise types (this split's segment only), each at a random volume."""
    out = np.empty((n, SR), dtype=np.int16)
    which = np.arange(n) % len(noise_names)            # equal share for every noise type
    for i in range(n):
        seg = noise_split[noise_names[which[i]]][split]
        s = int(rng.integers(0, len(seg) - SR))
        out[i] = np.round(seg[s:s + SR] * rng.uniform(0.0, 1.0)).astype(np.int16)
    return out


clean_files = drop_exact_duplicates(files)
print(f"dropped {len(files) - len(clean_files):,} extra copies of exact-duplicate recordings; "
      f"by split: {(files.split.value_counts() - clean_files.split.value_counts()).to_dict()}")

PREP_FILES = [ART / f"{kind}_{s}.{ext}" for s in SPLITS
              for kind, ext in (("waves", "npy"), ("labels", "npy"), ("meta", "csv"))]
WAVES, LABELS, META = {}, {}, {}
if all(p.exists() for p in PREP_FILES):              # cached from an earlier run (same DATA_SEED)
    for s in SPLITS:
        WAVES[s] = np.load(ART / f"waves_{s}.npy", mmap_mode="r")   # read-only, saves RAM
        LABELS[s] = np.load(ART / f"labels_{s}.npy")
        META[s] = pd.read_csv(ART / f"meta_{s}.csv")
else:
    rng = np.random.default_rng(DATA_SEED)
    for s in SPLITS:
        sel, n_per_class = select_split(clean_files, s, rng)
        speech = np.stack([pad_to_1s(read_wav(DATA_DIR / p)) for p in sel.path])
        WAVES[s] = np.concatenate([speech, silence_clips(s, n_per_class, rng)])
        LABELS[s] = np.array([CLASS_ID[c] for c in sel.label] + [CLASS_ID[SILENCE]] * n_per_class)
        META[s] = pd.concat([sel[["path", "word", "speaker"]].reset_index(drop=True),
                             pd.DataFrame({"path": [f"<silence {i}>" for i in range(n_per_class)],
                                           "word": SILENCE, "speaker": f"<silence-{s}>"})],
                            ignore_index=True)
        np.save(ART / f"waves_{s}.npy", WAVES[s])
        np.save(ART / f"labels_{s}.npy", LABELS[s])
        META[s].to_csv(ART / f"meta_{s}.csv", index=False)

class_table = pd.DataFrame({s: pd.Series(LABELS[s]).map(dict(enumerate(CLASSES))).value_counts()
                            for s in SPLITS}).reindex(CLASSES)
class_table.loc["total"] = class_table.sum()
save_table(class_table.T, "tab_splits")

# %% [markdown]
# ### Log-mel features
#
# Each clip becomes a log-mel spectrogram, computed here with PyTorch rather than an audio library:
#
# * **STFT.** A 25 ms Hann window (400 samples), a 10 ms hop (160 samples), and a 512-point FFT with centered
#   frames give 101 frames for one second.
# * **Mel filters.** The power spectrum is projected onto 40 triangular mel filters between 20 Hz and 8 kHz.
# * **Log.** The natural log is taken with a floor of 1e-6.
#
# Features are computed once and stored in `artifacts/` as raw log-mel values. Normalization is a modeling
# choice (Section 7), so it is applied inside training, with statistics taken from the training set only.

# %%
N_FFT, WIN, HOP = 512, 400, 160


def mel_filterbank(n_mels, n_fft=N_FFT, sr=SR, fmin=20.0, fmax=SR / 2):
    """Triangular filters equally spaced on the mel scale (HTK formula), shape (n_mels, n_fft // 2 + 1)."""
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid)), 0.0, None)
    return torch.tensor(fb, dtype=torch.float32)


def logmel(waves, n_mels=40, batch=2048):
    """(N, 16000) int16 or float waves -> (N, n_mels, 101) float32 log-mel spectrograms."""
    fb, win, out = mel_filterbank(n_mels), torch.hann_window(WIN), []
    for i in range(0, len(waves), batch):
        x = torch.as_tensor(np.asarray(waves[i:i + batch], dtype=np.float32) / 32768.0)
        spec = torch.stft(x, N_FFT, HOP, WIN, win, center=True, return_complex=True).abs() ** 2
        out.append(torch.log(fb @ spec + 1e-6).numpy())
    return np.concatenate(out)


def feature_path(split, n_mels):
    return ART / f"logmel{n_mels}_{split}.npy"


for n_mels in (40, 64):                                # 64 bands are one of the tuning options
    for split in SPLITS:
        if not feature_path(split, n_mels).exists():
            np.save(feature_path(split, n_mels), logmel(WAVES[split], n_mels))

X = {s: np.load(feature_path(s, 40)) for s in SPLITS}
Y = {s: LABELS[s] for s in SPLITS}
print({s: X[s].shape for s in SPLITS})

# %%
fig, axes = plt.subplots(2, 6, figsize=(15, 4.6), sharex=True, sharey=True)
for ax, c in zip(axes.ravel(), CLASSES):
    i = int(np.flatnonzero(Y["train"] == CLASS_ID[c])[3])
    ax.imshow(X["train"][i], origin="lower", aspect="auto", cmap="magma", vmin=-14, vmax=4)
    ax.set_title(c, fontsize=10)
    ax.grid(False)
for ax in axes[:, 0]:
    ax.set_ylabel("mel band")
for ax in axes[1]:
    ax.set_xlabel("frame (10 ms)")
fig.suptitle("Example log-mel spectrograms from the training set (one per class)")
plt.tight_layout()
show("fig_logmel_examples")
