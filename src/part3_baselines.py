# %% [markdown]
# ## 5. Baselines
#
# The baselines show what the convolutional models must beat.
#
# * **Majority class**: always predict the most frequent training class.
# * **Logistic regression on MFCC statistics**: 20 MFCCs (a DCT of the log-mel spectrogram) summarized by their
#   mean and standard deviation over time, plus the mean and standard deviation of their frame-to-frame
#   differences (80 features). This throws away the order of the sounds inside the word. The inverse
#   regularization strength C is chosen on validation.
# * **MLP on the full spectrogram**: two hidden layers of 256 units with dropout 0.2, trained with the same loop
#   as the CNNs (3 seeds).

# %%
def mfcc_stats(x, n=20):
    c = dct(x, type=2, axis=1, norm="ortho")[:, :n, :]          # (N, n, frames)
    d = np.diff(c, axis=2)
    return np.concatenate([c.mean(2), c.std(2), d.mean(2), d.std(2)], axis=1)


MF = {s: mfcc_stats(X[s]) for s in SPLITS}
mf_scaler = StandardScaler().fit(MF["train"])                    # training statistics only
logreg_rows, logreg_models = [], {}
for C in [0.01, 0.1, 1.0, 10.0]:
    clf = LogisticRegression(C=C, max_iter=3000).fit(mf_scaler.transform(MF["train"]), Y["train"])
    logreg_models[C] = clf
    logreg_rows.append({"C": C, **evaluate(clf.decision_function(mf_scaler.transform(MF["val"])), Y["val"])})
logreg_table = pd.DataFrame(logreg_rows).set_index("C")
BEST_C = logreg_table.acc.idxmax()
save_table(logreg_table.round(4), "tab_logreg")

# %%
MLP_CFGS = [make_cfg(model="mlp", hidden=256, layers=2, dropout=0.2, epochs=30, seed=s) for s in SEEDS]
mlp_runs = run_many(MLP_CFGS)

majority = int(np.bincount(Y["train"]).argmax())
maj_logits = np.full((len(Y["val"]), len(CLASSES)), -10.0)
maj_logits[:, majority] = 10.0


def mean_sd(values):
    return f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}" if len(values) > 1 else f"{values[0]:.4f}"


def seed_table(runs, y=None):
    """Mean ± SD over seeds of the validation metrics of a list of runs."""
    y = Y["val"] if y is None else y
    ms = [evaluate(r["val_logits"], y) for r in runs]
    return {k: mean_sd([m[k] for m in ms]) for k in ms[0]}


baseline_table = pd.DataFrame({
    "majority class": {k: f"{v:.4f}" for k, v in evaluate(maj_logits, Y["val"]).items()},
    f"logistic regression, MFCC stats (C={BEST_C})": {k: f"{v:.4f}" for k, v in logreg_rows[
        list(logreg_table.index).index(BEST_C)].items() if k != "C"},
    "MLP on spectrogram (3 seeds)": seed_table(mlp_runs),
}).T
save_table(baseline_table, "tab_baselines")

# %% [markdown]
# ## 6. Training cost and a smoke test
#
# Everything runs on a laptop CPU (Intel i7-1185G7, 4 cores). Before planning the tuning series, the cell below
# times one training epoch of each model: once with 4 threads in one process, and once with 1 thread, which is how
# each of the 4 parallel workers runs. With 4 workers, the effective cost of a run is the 1-thread time divided by 4.

# %%
def epoch_seconds(cfg, threads, n_batches=12):
    """Time for one training epoch, extrapolated from n_batches timed steps after 3 warm-up steps."""
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    model, xb = build_model(cfg), torch.randn(cfg["batch"], cfg["n_mels"], 101)
    opt, yb = make_optimizer(model, cfg), torch.randint(0, len(CLASSES), (cfg["batch"],))
    model.train()
    for i in range(3 + n_batches):
        if i == 3:
            t0 = time.perf_counter()
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    per_batch = (time.perf_counter() - t0) / n_batches
    return per_batch * math.ceil(len(Y["train"]) / cfg["batch"])


COST_MODELS = {
    "ResCNN width 16 (default)": make_cfg(width=16),
    "ResCNN width 32": make_cfg(width=32),
    "CRNN width 32, GRU 64": make_cfg(model="crnn", width=32, hidden=64),
    "MLP 2 x 256": make_cfg(model="mlp", hidden=256, layers=2),
}
cost_rows = []
for name, cfg in COST_MODELS.items():
    t4, t1 = epoch_seconds(cfg, 4), epoch_seconds(cfg, 1)
    cost_rows.append({"model": name, "params": n_params(build_model(cfg)), "epoch s (4 threads)": round(t4, 1),
                      "epoch s (1 thread)": round(t1, 1), "effective s / epoch with 4 workers": round(t1 / 4, 1),
                      "15-epoch run, min (4 workers)": round(15 * t1 / 4 / 60, 1)})
torch.set_num_threads(4)
cost_table = pd.DataFrame(cost_rows).set_index("model")
save_table(cost_table, "tab_cost", digits=1)

# %% [markdown]
# **Smoke test.** Three one-epoch runs check the whole pipeline in parallel workers: the ResCNN, the CRNN, and the
# noise-aware ResCNN used in the extension. They use seed 0, which no experiment uses, so they never mix with
# real results.

# %%
smoke = run_many([make_cfg(epochs=1, seed=0), make_cfg(model="crnn", epochs=1, seed=0),
                  make_cfg(epochs=1, seed=0, noise_aug={"p": 0.8, "snr": [-5, 20]})])
pd.DataFrame([summarize(r) for r in smoke], index=["ResCNN", "CRNN", "ResCNN + noise-aware"]).round(4)
