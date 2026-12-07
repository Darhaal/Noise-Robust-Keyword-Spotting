# %% [markdown]
# ## 10. Graduate extension: does the confidence stay honest under noise?
#
# **Question.** When the audio becomes noisy, does the model's confidence drop together with its accuracy, or does
# the model stay confident and wrong? Can noise-aware training, recalibration, or an ensemble keep the confidence
# honest, also for noise types never heard in training?
#
# **Corrupted test sets.** For each of the six noise types and each SNR in {20, 10, 5, 0, −5} dB, every test
# speech clip (commands and `_unknown_`) is mixed with a random crop of that noise type's **test** segment at the
# given SNR. Every `_silence_` clip is replaced by a crop of the same noise at a random volume, so the silence class
# also contains the new noise. The crops and volumes are seeded, so all models see identical inputs. Results are
# averaged over the four *seen* and the two *unseen* noise types separately.
#
# **Noisy validation set** (used only to fit a temperature): every validation speech clip is mixed with a random
# seen noise type, from the **validation** segments, at an SNR drawn uniformly from −5 to 20 dB.
#
# **Methods compared**
#
# | Method | Training | Calibration |
# |---|---|---|
# | Clean CNN, uncalibrated | final ResCNN, clean audio | none |
# | **Clean CNN + TS (clean val)**, the baseline | same | temperature fitted on clean validation |
# | Clean CNN + TS (noisy val) | same | temperature fitted on noisy validation |
# | Noise-aware CNN + TS (clean val) | final ResCNN, with 80% of training speech mixed with seen noise at SNR ~ U(−5, 20) dB | temperature fitted on clean validation |
# | Deep ensemble + TS, 5 clean CNNs | 5 seeds of the clean CNN, probabilities averaged | temperature fitted on clean validation |
# | Deep ensemble + TS, 5 noise-aware CNNs | 5 seeds of the noise-aware CNN, probabilities averaged | temperature fitted on clean validation |
#
# Single-model methods are averaged over the three seeds. The ensembles add seeds 7 and 99. Temperature scaling
# (Guo et al., 2017) divides the logits by one scalar T > 0 fitted by minimizing validation NLL. It changes the
# confidence but never the predicted class. For an ensemble, the temperature is applied to the log of the averaged
# probabilities.
#
# The ensembles are temperature-scaled as well, because the final configuration uses label smoothing. Label
# smoothing trains every member to put about 0.9 on the true class, so the raw probabilities are too flat on clean
# data, and averaging the members does not fix that. Without scaling, the ensembles would start the comparison
# with a handicap that has nothing to do with noise. The fitted temperatures below show the effect: T < 1 means
# the raw probabilities had to be sharpened.

# %%
from scipy.optimize import minimize_scalar

SNRS = [20, 10, 5, 0, -5]
ENS_SEEDS = SEEDS + [7, 99]
NOISE_AUG = {"p": 0.8, "snr": [-5, 20]}
CLEAN_RUNS = run_many([with_seed(FINAL, s) for s in ENS_SEEDS])
NA_RUNS = run_many([with_seed({**FINAL, "noise_aug": NOISE_AUG}, s) for s in ENS_SEEDS])
(ART / "noisy").mkdir(exist_ok=True)


def corrupted_features(split, noise_name, snr, seed):
    """Log-mel features of one split with every clip corrupted by one noise type at one SNR (cached)."""
    path = ART / "noisy" / f"{split}_{noise_name}_{snr}_{FINAL['n_mels']}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    rng = np.random.default_rng(seed)
    w, y = WAVES[split].astype(np.float32), LABELS[split]
    seg = noise_split[noise_name][split].astype(np.float32)
    crops = np.stack([seg[s:s + SR] for s in rng.integers(0, len(seg) - SR, len(w))])
    speech = y != CLASS_ID[SILENCE]
    w[speech] = mix_at_snr(w[speech], crops[speech], snr)
    w[~speech] = crops[~speech] * rng.uniform(0.0, 1.0, (~speech).sum())[:, None]
    feats = logmel(w, FINAL["n_mels"])
    np.save(path, feats)
    return feats


def noisy_validation_features(seed=11):
    path = ART / "noisy" / f"val_mixed_seen_{FINAL['n_mels']}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    rng = np.random.default_rng(seed)
    w, y = WAVES["val"].astype(np.float32), LABELS["val"]
    for i in np.flatnonzero(y != CLASS_ID[SILENCE]):
        seg = noise_split[SEEN_NOISE[rng.integers(len(SEEN_NOISE))]]["val"].astype(np.float32)
        s = rng.integers(0, len(seg) - SR)
        w[i] = mix_at_snr(w[i], seg[s:s + SR], rng.uniform(-5, 20))[0]
    feats = logmel(w, FINAL["n_mels"])
    np.save(path, feats)
    return feats


def logits_on(run, feats):
    cfg = run["cfg"]
    model = build_model(cfg)
    model.load_state_dict(run["state"])
    x = torch.from_numpy(np.array(feats, dtype=np.float32))   # copy, because the cached features are memory-mapped
    return predict(model, normalize(x, cfg["norm"], norm_stats(cfg["n_mels"])))


def fit_temperature(logits, y):
    """Scalar T minimizing the NLL of softmax(logits / T), searched over log T in [-3, 3]."""
    def nll(log_t):
        z = logits / np.exp(log_t)
        z = z - z.max(axis=1, keepdims=True)
        return -np.mean(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(axis=1)))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


CONDITIONS = ["clean"] + [(n, s) for n in SEEN_NOISE + UNSEEN_NOISE for s in SNRS]
COND_FEATS = {"clean": np.load(feature_path("test", FINAL["n_mels"]))}
for k, (n, s) in enumerate(CONDITIONS[1:]):
    COND_FEATS[(n, s)] = corrupted_features("test", n, s, seed=1000 + k)
NOISY_VAL = noisy_validation_features()

# logits of every run on every test condition, plus the two validation sets used for temperature scaling
EXT = {}
for kind, runs in (("clean", CLEAN_RUNS), ("na", NA_RUNS)):
    for seed, r in zip(ENS_SEEDS, runs):
        EXT[(kind, seed)] = {
            "cond": {c: logits_on(r, f) for c, f in COND_FEATS.items()},
            "T_clean": fit_temperature(r["val_logits"], Y["val"]),
            "T_noisy": fit_temperature(logits_on(r, NOISY_VAL), Y["val"]),
        }


def log_mean_probs(logit_list):
    """Log of the probabilities averaged over ensemble members, floored so the log stays finite."""
    return np.log(np.clip(np.mean([softmax_np(z) for z in logit_list], axis=0), 1e-12, None))


ENS_T = {kind: fit_temperature(log_mean_probs([r["val_logits"] for r in runs]), Y["val"])
         for kind, runs in (("clean", CLEAN_RUNS), ("na", NA_RUNS))}
T_TABLE = pd.DataFrame({f"{k} seed {s}": {"T (clean val)": v["T_clean"], "T (noisy val)": v["T_noisy"]}
                        for (k, s), v in EXT.items()}).T
for kind, t in ENS_T.items():
    T_TABLE.loc[f"{kind} ensemble, 5 seeds"] = [t, np.nan]
save_table(T_TABLE.round(3), "tab_temperature", digits=3)

# %% [markdown]
# **Clipping check.** `mix_at_snr` clips the mix to the 16-bit range, so a clipped clip is not exactly at its nominal
# SNR. The next cell replays the test-set mixing above (same crops, same seeds) and measures how often clipping
# happens and how far it moves the SNR of each speech clip. Rates are means over the 6 noise types.

# %%
clip_rows = []
speech_mask = LABELS["test"] != CLASS_ID[SILENCE]
for k, (n, s) in enumerate(CONDITIONS[1:]):
    rng = np.random.default_rng(1000 + k)                      # same seed and crops as corrupted_features
    w = WAVES["test"].astype(np.float32)
    seg = noise_split[n]["test"].astype(np.float32)
    crops = np.stack([seg[i:i + SR] for i in rng.integers(0, len(seg) - SR, len(w))])
    sp, nc = w[speech_mask], crops[speech_mask]
    ps, pn = np.mean(sp ** 2, axis=1) + 1e-8, np.mean(nc ** 2, axis=1) + 1e-8
    mixed = mix_at_snr(sp, nc, s)
    raw = sp + np.sqrt(ps / (pn * 10.0 ** (s / 10.0)))[:, None] * nc   # the same mix before clipping
    clipped = (raw < -32768) | (raw > 32767)
    shift = 10 * np.log10(ps / (np.mean((mixed - sp) ** 2, axis=1) + 1e-8)) - s
    clip_rows.append({"SNR (dB)": s, "clips with any clipping": clipped.any(axis=1).mean(),
                      "samples clipped": clipped.mean(), "mean SNR shift (dB)": shift.mean(),
                      "clips shifted > 0.5 dB": (np.abs(shift) > 0.5).mean(), "max shift (dB)": shift.max()})
CLIP_TABLE = (pd.DataFrame(clip_rows).groupby("SNR (dB)", sort=False)
              .agg({"clips with any clipping": "mean", "samples clipped": "mean", "mean SNR shift (dB)": "mean",
                    "clips shifted > 0.5 dB": "mean", "max shift (dB)": "max"}))
print(CLIP_TABLE.round(4).to_string())

# %%
def method_probs(method, cond):
    """List of probability arrays (one per seed, or one for an ensemble) of a method on one test condition."""
    if method == "Clean CNN, uncalibrated":
        return [softmax_np(EXT[("clean", s)]["cond"][cond]) for s in SEEDS]
    if method == "Clean CNN + TS (clean val)":
        return [softmax_np(EXT[("clean", s)]["cond"][cond] / EXT[("clean", s)]["T_clean"]) for s in SEEDS]
    if method == "Clean CNN + TS (noisy val)":
        return [softmax_np(EXT[("clean", s)]["cond"][cond] / EXT[("clean", s)]["T_noisy"]) for s in SEEDS]
    if method == "Noise-aware CNN + TS (clean val)":
        return [softmax_np(EXT[("na", s)]["cond"][cond] / EXT[("na", s)]["T_clean"]) for s in SEEDS]
    kind = ENSEMBLES[method]
    return [softmax_np(log_mean_probs([EXT[(kind, s)]["cond"][cond] for s in ENS_SEEDS]) / ENS_T[kind])]


ENSEMBLES = {"Deep ensemble + TS, 5 clean CNNs": "clean", "Deep ensemble + TS, 5 noise-aware CNNs": "na"}
METHODS = ["Clean CNN, uncalibrated", "Clean CNN + TS (clean val)", "Clean CNN + TS (noisy val)",
           "Noise-aware CNN + TS (clean val)", *ENSEMBLES]


def prob_metrics(p, y):
    pred, conf = p.argmax(1), p.max(1)
    return {"acc": float((pred == y).mean()), "confidence": float(conf.mean()),
            "ece": float(ece_score(conf, pred == y)),
            "nll": float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))),
            "brier": float(np.mean(np.sum((p - np.eye(len(CLASSES))[y]) ** 2, axis=1)))}


rows = []
for m in METHODS:
    for cond in CONDITIONS:
        for p in method_probs(m, cond):
            noise_name, snr = ("clean", "clean") if cond == "clean" else cond
            group = "clean" if cond == "clean" else "seen" if noise_name in SEEN_NOISE else "unseen"
            rows.append({"method": m, "noise": noise_name, "group": group, "snr": snr, **prob_metrics(p, Y["test"])})
EXT_ROWS = pd.DataFrame(rows)
EXT_TABLE = (EXT_ROWS.groupby(["method", "group", "snr"], sort=False)[["acc", "confidence", "ece", "nll", "brier"]]
             .mean().assign(gap=lambda t: t.confidence - t.acc))
save_table(EXT_TABLE[EXT_TABLE.index.get_level_values("snr").isin(["clean", 0, -5])].round(4), "tab_ext_summary")

# %% [markdown]
# **Per noise type.** The seen and unseen groups differ in more than novelty: at the same SNR, some noise types
# mask speech much more than others. The two tables split accuracy and the confidence gap at 0 dB by noise type
# (the first four columns are seen in training, the last two are not).

# %%
per_noise = EXT_ROWS[EXT_ROWS.snr == 0].groupby(["method", "noise"], sort=False)[["acc", "confidence"]].mean()
per_noise["gap"] = per_noise.confidence - per_noise.acc
NOISE_ORDER = SEEN_NOISE + UNSEEN_NOISE
display(save_table(per_noise.acc.unstack()[NOISE_ORDER].reindex(METHODS).round(3).rename_axis(columns="accuracy, 0 dB"),
                   "tab_noise_acc", digits=3))
save_table(per_noise.gap.unstack()[NOISE_ORDER].reindex(METHODS).round(3).rename_axis(columns="confidence − accuracy, 0 dB"),
           "tab_noise_gap", digits=3)

# %% [markdown]
# **Where the errors go.** The `_silence_` class is trained on crops of the four seen noise types. The table gives
# the share of speech clips (commands and `_unknown_`) that a model labels `_silence_`, averaged over the three
# seeds. Temperature scaling does not change the predicted class, so one row covers a model with or without it.

# %%
speech = Y["test"] != CLASS_ID[SILENCE]


def silence_share(kind, cond):
    return np.mean([(EXT[(kind, s)]["cond"][cond].argmax(1)[speech] == CLASS_ID[SILENCE]).mean() for s in SEEDS])


save_table(pd.DataFrame({(name, f"{snr} dB"): {"clean audio": silence_share(kind, "clean"),
                                    **{n: silence_share(kind, (n, snr)) for n in NOISE_ORDER}}
              for kind, name in (("clean", "clean CNN"), ("na", "noise-aware CNN")) for snr in (0, -5)}).T.round(3), "tab_silence", digits=3)

# %%
fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
palette = dict(zip(METHODS, ["#8C8C8C", "#4C72B0", "#8172B3", "#55A868", "#DD8452", "#C44E52"]))
xs = ["clean"] + SNRS
for col, group in enumerate(["seen", "unseen"]):
    for m in METHODS:
        t = EXT_TABLE.loc[m]
        vals = [t.loc[("clean", "clean")]] + [t.loc[(group, s)] for s in SNRS]
        for row, metric in enumerate(["acc", "ece", "gap"]):
            axes[row, col].plot(range(len(xs)), [v[metric] for v in vals], marker="o", color=palette[m],
                                label=m, ls="--" if "uncalibrated" in m else "-")
    axes[0, col].set_title(f"{group} noise types")
for row, lbl in enumerate(["accuracy", "expected calibration error", "mean confidence − accuracy"]):
    axes[row, 0].set_ylabel(lbl)
axes[2, 0].axhline(0, color="black", lw=0.8)
axes[2, 1].axhline(0, color="black", lw=0.8)
for ax in axes[2]:
    ax.set_xticks(range(len(xs)), ["clean"] + [f"{s} dB" for s in SNRS])
    ax.set_xlabel("signal-to-noise ratio")
axes[0, 1].legend(fontsize=8, loc="lower left")
plt.tight_layout()
show("fig_noise_snr")

# %% [markdown]
# ### Reliability and selective prediction
#
# A reliability diagram bins test clips by confidence and plots the accuracy in each bin. A calibrated model lies
# on the diagonal, and bars below it mean overconfidence. The risk–coverage curve sorts clips from most to least
# confident and shows the error rate among the clips the model keeps. If confidence is informative, rejecting the
# least confident clips lowers the error quickly. AURC is the area under that curve (lower is better). The plotted
# curves start at 1% coverage, because the first points rest on one or two clips. AURC uses the whole curve.

# %%
def pooled(method, group, snr):
    """Concatenate predictions over the noise types of a group (first seed for single models)."""
    names = SEEN_NOISE if group == "seen" else UNSEEN_NOISE
    return np.concatenate([method_probs(method, (n, snr))[0] for n in names]), np.tile(Y["test"], len(names))


def risk_coverage(p, y):
    conf, correct = p.max(1), p.argmax(1) == y
    err = 1.0 - correct[np.argsort(-conf)]
    risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    return np.arange(1, len(err) + 1) / len(err), risk


SHOW = ["Clean CNN + TS (clean val)", "Clean CNN + TS (noisy val)", "Noise-aware CNN + TS (clean val)",
        "Deep ensemble + TS, 5 clean CNNs"]
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
bins = np.linspace(0, 1, 11)
for j, m in enumerate(SHOW):
    p, y = pooled(m, "unseen", 0)
    conf, correct = p.max(1), p.argmax(1) == y
    idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
    acc_b = [correct[idx == b].mean() if (idx == b).any() else np.nan for b in range(10)]
    axes[0, j].bar(bins[:-1] + 0.05, acc_b, width=0.1, color=palette[m], edgecolor="white")
    axes[0, j].plot([0, 1], [0, 1], color="black", lw=0.8)
    axes[0, j].set(title=f"{m}\nunseen noise, 0 dB", xlabel="confidence", ylabel="accuracy", xlim=(0, 1),
                   ylim=(0, 1))
aurc_rows = []
for col, (group, snr) in enumerate([("seen", 5), ("unseen", 5), ("seen", 0), ("unseen", 0)]):
    for m in METHODS:
        p, y = pooled(m, group, snr)
        cov, risk = risk_coverage(p, y)
        keep = cov >= 0.01
        axes[1, col].plot(cov[keep], risk[keep], color=palette[m], label=m, ls="--" if "uncalibrated" in m else "-")
        aurc_rows.append({"method": m, "condition": f"{group}, {snr} dB", "AURC": risk.mean(),
                          "error at 100% coverage": risk[-1], "error at 80% coverage": risk[int(0.8 * len(risk)) - 1]})
    axes[1, col].set(title=f"Risk-coverage, {group} noise, {snr} dB", xlabel="coverage", ylabel="error among kept")
axes[1, 0].legend(fontsize=7)
plt.tight_layout()
show("fig_reliability_risk")
save_table(pd.DataFrame(aurc_rows).pivot(index="method", columns="condition", values="AURC").reindex(METHODS).round(4),
           "tab_aurc")

# %% [markdown]
# ### Is the difference real?
#
# The cluster bootstrap from Section 9 is repeated for the key comparisons at 0 dB, pooled over the noise types of
# each group. ECE is not an average of per-clip values, so it is recomputed on every resample.

# %%
def bootstrap_metric_diff(pa, pb, y, clusters, metric, n_boot=1000, seed=0):
    """Difference metric(a) - metric(b) with a 95% interval from resampling whole clusters."""
    ids, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(ids))]
    rng = np.random.default_rng(seed)
    point = prob_metrics(pa, y)[metric] - prob_metrics(pb, y)[metric]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])
        boots.append(prob_metrics(pa[idx], y[idx])[metric] - prob_metrics(pb[idx], y[idx])[metric])
    return point, *np.percentile(boots, [2.5, 97.5])


BASELINE = "Clean CNN + TS (clean val)"
sig_rows = []
for group in ["seen", "unseen"]:
    n_types = len(SEEN_NOISE if group == "seen" else UNSEEN_NOISE)
    clusters = np.tile(CLUSTERS_TEST.astype(str), n_types)   # one speaker = one cluster across noise types
    pb, y = pooled(BASELINE, group, 0)
    for m in ["Clean CNN + TS (noisy val)", "Noise-aware CNN + TS (clean val)", "Deep ensemble + TS, 5 clean CNNs"]:
        pa, _ = pooled(m, group, 0)
        for metric in ["acc", "ece"]:
            d, lo, hi = bootstrap_metric_diff(pa, pb, y, clusters, metric)
            sig_rows.append({"group": group, "comparison": f"{m} − baseline", "metric": metric, "Δ": d,
                             "95% CI low": lo, "95% CI high": hi,
                             "significant": "yes" if lo > 0 or hi < 0 else "no"})
save_table(pd.DataFrame(sig_rows).round(4), "tab_ext_bootstrap", index=False)
