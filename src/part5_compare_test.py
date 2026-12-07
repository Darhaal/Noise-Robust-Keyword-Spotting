# %% [markdown]
# ## 8. Architecture comparison and ablations
#
# Every model here uses the final training settings and three seeds.
#
# * **CRNN** replaces the residual CNN: convolutions plus a bidirectional GRU over time, same width.
# * **Ablation: no residual connections.** The same ResCNN with the skip connections removed.
# * **Ablation: no augmentation.** Only run if the final configuration adopted augmentation.
#
# The MLP baseline from Section 5 is listed for reference. It has its own settings, so it is not a controlled
# comparison.

# %%
ARCH_CFGS = {
    "CRNN": {**FINAL, "model": "crnn", "hidden": 64},
    "ResCNN without residual connections": {**FINAL, "residual": False},
}
AUG_OFF = {k: 0 for k in ("time_shift", "spec_freq", "spec_time") if FINAL[k]}
if AUG_OFF:
    ARCH_CFGS["ResCNN without augmentation"] = {**FINAL, **AUG_OFF}
arch_runs = run_many([with_seed(c, s) for c in ARCH_CFGS.values() for s in SEEDS])   # one call keeps all workers busy
MODELS = {"ResCNN (final)": FINAL_RUNS}
MODELS.update({name: arch_runs[k * len(SEEDS):(k + 1) * len(SEEDS)] for k, name in enumerate(ARCH_CFGS)})
MODELS["MLP baseline"] = mlp_runs

save_table(pd.DataFrame({name: {"parameters": runs[0]["params"], **seed_table(runs)} for name, runs in MODELS.items()}).T,
           "tab_models_val")

# %% [markdown]
# ## 9. Final test evaluation
#
# The test set is used here for the first time. Every model above is frozen: the configurations, the kept
# checkpoints and the logistic-regression C were all chosen on validation.
#
# Differences between models are tested with a **cluster bootstrap over speakers**. Clips of one speaker are not
# independent, so whole speakers are resampled (2,000 resamples). Each `_silence_` clip counts as its own cluster.
# For three-seed models, a clip's correctness is averaged over the seeds.

# %%
def test_logits(run):
    cfg = run["cfg"]
    model = build_model(cfg)
    model.load_state_dict(run["state"])
    x = normalize(torch.from_numpy(np.load(feature_path("test", cfg["n_mels"]))), cfg["norm"], norm_stats(cfg["n_mels"]))
    return predict(model, x)


TEST_LOGITS = {name: [test_logits(r) for r in runs] for name, runs in MODELS.items()}
TEST_LOGITS["logistic regression (MFCC stats)"] = [
    logreg_models[BEST_C].decision_function(mf_scaler.transform(MF["test"]))]

test_table = pd.DataFrame({name: {k: mean_sd([evaluate(z, Y["test"])[k] for z in zs])
                                  for k in ("acc", "macro_f1", "far", "frr", "nll", "ece")}
                           for name, zs in TEST_LOGITS.items()}).T
save_table(test_table, "tab_test")

# %%
CLUSTERS_TEST = np.where(META["test"].word == SILENCE, META["test"].path, META["test"].speaker)


def mean_correct(logit_list, y):
    return np.mean([z.argmax(1) == y for z in logit_list], axis=0)


def cluster_bootstrap_diff(a, b, clusters, n_boot=2000, seed=0):
    """Accuracy difference a - b with a 95% interval from resampling whole clusters (speakers)."""
    _, inv = np.unique(clusters, return_inverse=True)
    sums, sizes = np.bincount(inv, a - b), np.bincount(inv)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sizes), (n_boot, len(sizes)))
    boots = sums[picks].sum(1) / sizes[picks].sum(1)
    return (a - b).mean(), *np.percentile(boots, [2.5, 97.5])


ref = mean_correct(TEST_LOGITS["ResCNN (final)"], Y["test"])
boot_rows = []
for other in [n for n in TEST_LOGITS if n != "ResCNN (final)"]:
    d, lo, hi = cluster_bootstrap_diff(ref, mean_correct(TEST_LOGITS[other], Y["test"]), CLUSTERS_TEST)
    boot_rows.append({"comparison": f"ResCNN (final) − {other}", "Δ accuracy": d, "95% CI low": lo,
                      "95% CI high": hi, "significant": "yes" if lo > 0 or hi < 0 else "no"})
save_table(pd.DataFrame(boot_rows).set_index("comparison").round(4), "tab_bootstrap")

# %%
cm = sum(confusion_matrix(Y["test"], z.argmax(1), labels=range(len(CLASSES)))
         for z in TEST_LOGITS["ResCNN (final)"])
cm_norm = cm / cm.sum(axis=1, keepdims=True)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
im = axes[0].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
axes[0].set_xticks(range(len(CLASSES)), CLASSES, rotation=60, ha="right")
axes[0].set_yticks(range(len(CLASSES)), CLASSES)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        if cm_norm[i, j] >= 0.01:
            axes[0].text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                         color="white" if cm_norm[i, j] > 0.5 else "black")
axes[0].set(title="ResCNN (final) on test, rows = true class (3 seeds pooled)", xlabel="predicted", ylabel="true")
axes[0].grid(False)
per_class = pd.DataFrame({name: [np.mean([(z.argmax(1)[Y["test"] == c] == c).mean() for z in TEST_LOGITS[name]])
                                 for c in range(len(CLASSES))]
                          for name in ["ResCNN (final)", "CRNN", "MLP baseline"]}, index=CLASSES)
per_class.plot.barh(ax=axes[1], width=0.8)
axes[1].set(xlabel="accuracy", xlim=(0.5, 1.0))
axes[1].set_title("Test accuracy per class (mean over seeds)", pad=26)
axes[1].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9)
axes[1].invert_yaxis()
plt.tight_layout()
show("fig_test_classes")
