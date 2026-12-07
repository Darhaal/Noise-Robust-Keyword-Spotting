# %% [markdown]
# ## 7. Controlled tuning
#
# **Protocol.** Tuning runs in three groups. Each group starts from the current base configuration.
#
# 1. The base is trained with all three seeds. The standard deviation over seeds measures run-to-run noise.
# 2. **Screening.** Every variant changes exactly one setting of the base and is trained once (seed 17).
# 3. **Confirmation.** A variant that beats the base mean by more than one seed standard deviation is retrained
#    with seeds 42 and 123.
# 4. **Adoption.** Within each series, the best confirmed variant is adopted if its 3-seed mean still beats the
#    base mean by more than one standard deviation (the same rule as in Project 1).
#
# The adopted changes of a group form the base of the next group, whose 3-seed base run also checks that the
# changes work together. Earlier results therefore guide later decisions, and every variant, adopted or not, stays
# in the tables.
#
# | Group | Series |
# |---|---|
# | 1. Input and architecture | E1 normalization, E2 mel bands, E3 depth, E4 width, E5 initialization, E6 activation |
# | 2. Optimization | E7 optimizer, E8 learning rate, E9 learning-rate schedule, E10 batch size |
# | 3. Regularization | E11 dropout, E12 weight decay, E13 data augmentation, E14 label smoothing |
#
# SGD is screened with a learning rate of 0.05, because the AdamW rate of 0.001 is far too small for plain SGD and
# the comparison would only show that.

# %%
GROUPS = {
    "1. Input and architecture": {
        "E1 normalization": [("per-utterance", {"norm": "utterance"}), ("none", {"norm": "none"})],
        "E2 mel bands": [("64 bands", {"n_mels": 64})],
        "E3 depth": [("2 blocks", {"n_blocks": 2}), ("4 blocks", {"n_blocks": 4})],
        "E4 width": [("24 channels", {"width": 24}), ("32 channels", {"width": 32})],
        "E5 initialization": [("Kaiming normal", {"init": "kaiming"}), ("Xavier uniform", {"init": "xavier"})],
        "E6 activation": [("GELU", {"act": "gelu"}), ("SiLU", {"act": "silu"})],
    },
    "2. Optimization": {
        "E7 optimizer": [("Adam (L2)", {"optimizer": "adam"}), ("SGD + Nesterov, lr 0.05", {"optimizer": "sgd",
                                                                                            "lr": 0.05})],
        "E8 learning rate": [("lr 3e-4", {"lr": 3e-4}), ("lr 3e-3", {"lr": 3e-3})],
        "E9 LR schedule": [("constant", {"schedule": "constant"}), ("step", {"schedule": "step"}),
                           ("one-cycle", {"schedule": "onecycle"})],
        "E10 batch size": [("batch 64", {"batch": 64}), ("batch 256", {"batch": 256})],
    },
    "3. Regularization": {
        "E11 dropout": [("dropout 0.2", {"dropout": 0.2})],
        "E12 weight decay": [("weight decay 1e-3", {"weight_decay": 1e-3})],
        "E13 augmentation": [("time shift ±10 frames", {"time_shift": 10}),
                             ("SpecAugment (8 bands, 20 frames)", {"spec_freq": 8, "spec_time": 20}),
                             ("both", {"time_shift": 10, "spec_freq": 8, "spec_time": 20})],
        "E14 label smoothing": [("label smoothing 0.1", {"label_smoothing": 0.1})],
    },
}


def val_acc(run):
    return evaluate(run["val_logits"], Y["val"])["acc"]


def with_seed(cfg, seed):
    return {**cfg, "seed": seed}


def tune_group(base, series):
    """Screen, confirm and adopt one group of series. Returns (table, adopted changes, base runs)."""
    base_runs = run_many([with_seed(base, s) for s in SEEDS])
    b = np.array([val_acc(r) for r in base_runs])
    mu, sd = b.mean(), b.std(ddof=1)
    variants = [(name, lbl, ov) for name, vs in series.items() for lbl, ov in vs]
    screen = run_many([with_seed({**base, **ov}, SEEDS[0]) for _, _, ov in variants])
    cands = [v for v, r in zip(variants, screen) if val_acc(r) > mu + sd]
    confirm = run_many([with_seed({**base, **ov}, s) for _, _, ov in cands for s in SEEDS[1:]])
    rows, best = [{"series": "base", "variant": "base", "seeds": 3, "val acc": mean_sd(b),
                   "Δ vs base": 0.0, "decision": f"threshold = base + 1 SD = {mu + sd:.4f}"}], {}
    for (name, lbl, ov), r in zip(variants, screen):
        accs = [val_acc(r)]
        if (name, lbl, ov) in cands:
            i = cands.index((name, lbl, ov))
            accs += [val_acc(x) for x in confirm[2 * i:2 * i + 2]]
        m = float(np.mean(accs))
        if len(accs) == 1:
            decision = "rejected at screening"
        elif m > mu + sd:
            decision = "passes"
            if m > best.get(name, (None, -1))[1]:
                best[name] = (ov, m, lbl)
        else:
            decision = "not confirmed"
        rows.append({"series": name, "variant": lbl, "seeds": len(accs), "val acc": mean_sd(accs),
                     "Δ vs base": m - mu, "decision": decision})
    table = pd.DataFrame(rows)
    adopted = {}
    for name, (ov, m, lbl) in best.items():                # series order: E7 before E8, so SGD keeps its lr
        where = (table.series == name) & (table.variant == lbl)
        if set(ov) & set(adopted):
            table.loc[where, "decision"] = "passes, but changes a setting adopted earlier in this group"
            continue
        adopted.update(ov)
        table.loc[where, "decision"] = "ADOPTED"
    return table, adopted, base_runs


TUNING, BASES, base = {}, {}, dict(DEFAULT)
for group, series in GROUPS.items():
    table, adopted, base_runs = tune_group(base, series)
    TUNING[group], BASES[group] = table, (base, base_runs)
    print(f"{group}: adopted {adopted if adopted else 'nothing'}")
    base = {**base, **adopted}
FINAL = base
FINAL_RUNS = run_many([with_seed(FINAL, s) for s in SEEDS])
print("final configuration (changes from DEFAULT):", {k: v for k, v in FINAL.items() if DEFAULT[k] != v})
print("final validation accuracy:", mean_sd([val_acc(r) for r in FINAL_RUNS]))

# %%
for k, (group, table) in enumerate(TUNING.items(), 1):
    save_table(table, f"tab_tuning_{k}", index=False)
    print(group)
    display(table.style.format({"Δ vs base": "{:+.4f}"}).hide(axis="index"))

# %%
fig, ax = plt.subplots(figsize=(11, 6))
plot_rows = pd.concat([t.assign(group=g) for g, t in TUNING.items()])
plot_rows = plot_rows[plot_rows.series != "base"].iloc[::-1]
colors = plot_rows.decision.map(lambda d: "#55A868" if d == "ADOPTED" else "#C44E52" if d == "not confirmed"
                                else "#8C8C8C")
ax.barh(plot_rows.series + ": " + plot_rows.variant, plot_rows["Δ vs base"], color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set(xlabel="validation accuracy − base mean of its group",
       title="Tuning series (green = adopted, red = passed screening but not confirmed, gray = rejected)")
plt.tight_layout()
show("fig_tuning")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for (lbl, runs), color in zip([("DEFAULT (group 1 base)", BASES["1. Input and architecture"][1]),
                               ("final configuration", FINAL_RUNS)], ["#8C8C8C", "#4C72B0"]):
    for k, r in enumerate(runs):
        h = pd.DataFrame(r["history"])
        axes[0].plot(h.epoch, h.train_loss, color=color, alpha=0.8, label=lbl if k == 0 else None)
        axes[0].plot(h.epoch, h.val_loss, color=color, ls="--", alpha=0.8)
        axes[1].plot(h.epoch, h.val_acc, color=color, alpha=0.8, label=lbl if k == 0 else None)
axes[0].set(title="Loss (solid = train, dashed = validation)", xlabel="epoch", ylabel="cross-entropy")
axes[1].set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy")
axes[0].legend()
axes[1].legend()
plt.tight_layout()
show("fig_learning_curves")
