# %% [markdown]
# ## 4. Models, training loop and evaluation metrics
#
# ### Models
#
# * **ResCNN**, the main model, in the style of *res8* (Tang and Lin, 2018). A 3 × 3 convolution and average
#   pooling shrink the 40 × 101 spectrogram, then residual blocks of two 3 × 3 convolutions with batch norm
#   follow, then global average pooling and a linear layer. Width, depth, pooling, activation and the residual
#   connections are all configurable, so the tuning series and the ablations use the same class. The default
#   width is 16 channels, close to *res8-narrow* (19 channels), because on this laptop CPU a width of 32 trains
#   about 2.5 times as slowly (Section 6).
# * **CRNN**, for the architecture comparison. Two convolution blocks shrink the frequency axis, a bidirectional
#   GRU reads the 101 frames, and its outputs are averaged over time.
# * **MLP**, used only as a baseline. It sees the flattened spectrogram, so it has no notion of local
#   time-frequency patterns.

# %%
def make_act(name):
    return {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "elu": nn.ELU, "tanh": nn.Tanh}[name]()


class ResBlock(nn.Module):
    """Two 3x3 convolutions with batch norm. With residual=True the block input is added before the last activation."""

    def __init__(self, ch, act, residual):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch)
        self.conv2, self.bn2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch)
        self.act1, self.act2 = make_act(act), make_act(act)
        self.residual = residual

    def forward(self, x):
        h = self.act1(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act2(h + x if self.residual else h)


class ResCNN(nn.Module):
    """res8-style keyword-spotting CNN: stem conv + average pooling, residual blocks, global average pooling."""

    def __init__(self, n_classes=12, width=32, n_blocks=3, pool=(4, 3), act="relu", residual=True, dropout=0.0):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
                                  make_act(act), nn.AvgPool2d(pool))
        self.blocks = nn.Sequential(*[ResBlock(width, act, residual) for _ in range(n_blocks)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(width, n_classes)

    def forward(self, x):                               # x: (batch, n_mels, frames)
        h = self.blocks(self.stem(x.unsqueeze(1).contiguous(memory_format=torch.channels_last)))
        return self.head(self.drop(h.mean(dim=(2, 3))))


class CRNN(nn.Module):
    """Two conv blocks (frequency pooling 4 then 2), a bidirectional GRU over time, mean over time."""

    def __init__(self, n_classes=12, n_mels=40, width=32, hidden=64, act="relu", dropout=0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), make_act(act), nn.MaxPool2d((4, 1)),
            nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), make_act(act),
            nn.MaxPool2d((2, 1)))
        self.gru = nn.GRU(width * (n_mels // 8), hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):
        h = self.conv(x.unsqueeze(1).contiguous(memory_format=torch.channels_last))  # (batch, width, n_mels/8, frames)
        b, c, f, t = h.shape
        h, _ = self.gru(h.permute(0, 3, 1, 2).reshape(b, t, c * f))
        return self.head(self.drop(h.mean(dim=1)))


class MLP(nn.Module):
    """Baseline: fully connected layers on the flattened spectrogram."""

    def __init__(self, n_classes=12, n_in=40 * 101, hidden=256, layers=2, act="relu", dropout=0.0):
        super().__init__()
        mods, d = [nn.Flatten()], n_in
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), make_act(act), nn.Dropout(dropout)]
            d = hidden
        self.net = nn.Sequential(*mods, nn.Linear(d, n_classes))

    def forward(self, x):
        return self.net(x)


def init_weights(model, scheme):
    """'default' keeps PyTorch's initialization. The others re-initialize every conv and linear weight."""
    if scheme == "default":
        return
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if scheme == "kaiming":
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif scheme == "xavier":
                nn.init.xavier_uniform_(m.weight)
            elif scheme == "orthogonal":
                nn.init.orthogonal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def build_model(cfg):
    if cfg["model"] == "rescnn":
        m = ResCNN(width=cfg["width"], n_blocks=cfg["n_blocks"], pool=tuple(cfg["pool"]), act=cfg["act"],
                   residual=cfg["residual"], dropout=cfg["dropout"])
    elif cfg["model"] == "crnn":
        m = CRNN(n_mels=cfg["n_mels"], width=cfg["width"], hidden=cfg["hidden"], act=cfg["act"],
                 dropout=cfg["dropout"])
    elif cfg["model"] == "mlp":
        m = MLP(n_in=cfg["n_mels"] * 101, hidden=cfg["hidden"], layers=cfg["layers"], act=cfg["act"],
                dropout=cfg["dropout"])
    else:
        raise ValueError(cfg["model"])
    init_weights(m, cfg["init"])
    return m.to(memory_format=torch.channels_last)      # ~1.6x faster convolutions on this CPU (oneDNN)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


pd.DataFrame({name: {"parameters": n_params(m)} for name, m in {
    "ResCNN (width 16, 3 blocks; default)": ResCNN(width=16), "ResCNN (width 32, 3 blocks)": ResCNN(width=32),
    "CRNN (width 32, GRU 64)": CRNN(), "MLP (2 x 256)": MLP()}.items()}).T

# %% [markdown]
# ### Training loop
#
# Every run is described by one configuration dictionary. `DEFAULT` is the starting point of the tuning series in
# Section 7. Each tuning variant changes one factor of the base and keeps the rest fixed.
#
# * **Normalization** happens inside the loop: `global` uses per-band mean and standard deviation from the training
#   set, `utterance` standardizes each clip on its own, `none` leaves the raw log-mel values.
# * **Augmentation** works on the spectrogram: a random time shift of up to `time_shift` frames, plus SpecAugment
#   masks of up to `spec_freq` mel bands and `spec_time` frames (Park et al., 2019).
# * **Noise-aware training** (`noise_aug`, used only in the extension) mixes training speech with a random crop of a
#   *seen* noise type at a random SNR, then recomputes the log-mel features for that batch.
# * **Model selection.** After every epoch the model is scored on the validation set. The checkpoint with the best
#   validation accuracy is kept (ties go to the lower validation loss), and training stops after `patience` epochs
#   without improvement.
#
# Runs are cached in `artifacts/runs/<hash>.pt`. They hold the configuration, the learning curves, the
# validation logits of the kept checkpoint and its weights. Test logits are computed only in the final test
# section.

# %%
DATA_VERSION = "v1"        # change this if the data preparation changes, so old cached runs are not reused

DEFAULT = dict(
    model="rescnn", width=16, n_blocks=3, pool=[4, 3], hidden=64, layers=2, act="relu", residual=True,
    dropout=0.0, init="default", n_mels=40, norm="global", optimizer="adamw", lr=1e-3, weight_decay=1e-4,
    schedule="cosine", epochs=15, batch=128, patience=5, label_smoothing=0.0,
    time_shift=0, spec_freq=0, spec_time=0, noise_aug=None, seed=17)


def make_cfg(**changes):
    unknown = set(changes) - set(DEFAULT)
    assert not unknown, f"unknown config keys: {unknown}"
    return {**DEFAULT, **changes}


def run_key(cfg):
    return hashlib.md5(json.dumps({**cfg, "_data": DATA_VERSION}, sort_keys=True).encode()).hexdigest()[:16]


def run_path(cfg):
    return RUNS / f"{run_key(cfg)}.pt"


def norm_stats(n_mels):
    """Per-band mean and std of the training log-mel features (training data only), cached on disk."""
    p = ART / f"normstats{n_mels}.npz"
    if not p.exists():
        x = np.load(feature_path("train", n_mels))
        np.savez(p, mu=x.mean(axis=(0, 2)), sd=x.std(axis=(0, 2)))
    d = np.load(p)
    return torch.from_numpy(d["mu"].astype(np.float32)), torch.from_numpy(d["sd"].astype(np.float32))


def normalize(x, how, stats):
    if how == "global":
        mu, sd = stats
        return (x - mu[:, None]) / sd[:, None]
    if how == "utterance":
        return (x - x.mean(dim=(1, 2), keepdim=True)) / (x.std(dim=(1, 2), keepdim=True) + 1e-5)
    return x


def augment(x, cfg, gen):
    """Random time shift (padded with each clip's minimum) and SpecAugment frequency/time masks (set to 0)."""
    b, m, t = x.shape
    if cfg["time_shift"]:
        k = cfg["time_shift"]
        shift = torch.randint(-k, k + 1, (b, 1), generator=gen)
        src = torch.arange(t)[None, :] - shift                         # source frame of every output frame
        valid = (src >= 0) & (src < t)
        x = torch.gather(x, 2, src.clamp(0, t - 1)[:, None, :].expand(b, m, t))
        x = torch.where(valid[:, None, :], x, x.amin(dim=(1, 2), keepdim=True))
    for size, axis_len, dim in ((cfg["spec_freq"], m, 1), (cfg["spec_time"], t, 2)):
        if size:
            w = torch.randint(0, size + 1, (b, 1), generator=gen)
            start = (torch.rand(b, 1, generator=gen) * (axis_len - w + 1)).long()
            pos = torch.arange(axis_len)[None, :]
            mask = (pos >= start) & (pos < start + w)
            x = x.masked_fill(mask[:, :, None] if dim == 1 else mask[:, None, :], 0.0)
    return x


def mix_at_snr(speech, noise_crop, snr_db):
    """Add noise to speech (float arrays, last axis = samples) so that 10 log10(P_speech / P_noise) = snr_db."""
    ps = np.mean(speech ** 2, axis=-1, keepdims=True) + 1e-8
    pn = np.mean(noise_crop ** 2, axis=-1, keepdims=True) + 1e-8
    gain = np.sqrt(ps / (pn * 10.0 ** (np.reshape(snr_db, (-1, 1)) / 10.0)))
    return np.clip(speech + gain * noise_crop, -32768, 32767)


def make_optimizer(model, cfg):
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9, nesterov=True,
                               weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "adam":                     # L2 penalty added to the gradient
        return torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "adamw":                    # decoupled weight decay
        return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    raise ValueError(cfg["optimizer"])


def make_scheduler(opt, cfg, steps_per_epoch):
    """Returns (scheduler, per_step). 'step' decays by 10x at 50% and 75% of the epochs."""
    total = cfg["epochs"] * steps_per_epoch
    s = cfg["schedule"]
    if s == "constant":
        return None, False
    if s == "step":
        e = cfg["epochs"]
        return torch.optim.lr_scheduler.MultiStepLR(opt, [e // 2, (3 * e) // 4], 0.1), False
    if s == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, total), True
    if s == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total), True
    raise ValueError(s)


@torch.no_grad()
def predict(model, x, batch=1024):
    model.eval()
    return np.concatenate([model(x[i:i + batch]).numpy() for i in range(0, len(x), batch)])


def summarize(out):
    h = out["history"]
    return {"key": run_key(out["cfg"]), "val_acc": h[out["best_epoch"] - 1]["val_acc"],
            "val_loss": h[out["best_epoch"] - 1]["val_loss"], "best_epoch": out["best_epoch"],
            "epochs_run": len(h), "minutes": out["seconds"] / 60, "params": out["params"]}


def train_run(cfg, threads=1):
    """Train one configuration (or load it from the cache) and return a short summary."""
    path = run_path(cfg)
    if path.exists():
        return summarize(torch.load(path, weights_only=False))
    t0 = time.time()
    torch.set_num_threads(threads)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])

    x_tr = np.load(feature_path("train", cfg["n_mels"]), mmap_mode="r")
    y_tr = np.load(ART / "labels_train.npy")
    x_va = torch.from_numpy(np.load(feature_path("val", cfg["n_mels"])))
    y_va = np.load(ART / "labels_val.npy")
    stats = norm_stats(cfg["n_mels"])
    x_va = normalize(x_va, cfg["norm"], stats)

    na = cfg["noise_aug"]
    if na:                                              # noise-aware training needs the raw waveforms
        waves_tr = np.load(ART / "waves_train.npy", mmap_mode="r")
        segs = [noise_split[n]["train"].astype(np.float32) for n in SEEN_NOISE]

    def batch_features(idx):
        if not na:
            return torch.from_numpy(np.asarray(x_tr[idx]))
        w = np.asarray(waves_tr[idx], dtype=np.float32)
        use = (y_tr[idx] != CLASS_ID[SILENCE]) & (rng.random(len(idx)) < na["p"])
        for i in np.flatnonzero(use):
            seg = segs[rng.integers(len(segs))]
            s = rng.integers(0, len(seg) - SR)
            w[i] = mix_at_snr(w[i], seg[s:s + SR], rng.uniform(*na["snr"]))[0]
        return torch.from_numpy(logmel(w, cfg["n_mels"]))

    model = build_model(cfg)
    opt = make_optimizer(model, cfg)
    n, bs = len(y_tr), cfg["batch"]
    sched, per_step = make_scheduler(opt, cfg, math.ceil(n / bs))
    hist, best, best_state, best_logits, bad = [], (-1.0, np.inf), None, None, 0
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        perm, total = rng.permutation(n), 0.0
        for i in range(0, n, bs):
            idx = np.sort(perm[i:i + bs])                # sorted reads are faster from the memory map
            xb = augment(normalize(batch_features(idx), cfg["norm"], stats), cfg, gen)
            loss = F.cross_entropy(model(xb), torch.from_numpy(y_tr[idx]).long(),
                                   label_smoothing=cfg["label_smoothing"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None and per_step:
                sched.step()
            total += loss.item() * len(idx)
        if sched is not None and not per_step:
            sched.step()
        logits = predict(model, x_va)
        v_loss = F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y_va).long()).item()
        v_acc = float((logits.argmax(1) == y_va).mean())
        hist.append({"epoch": ep, "train_loss": total / n, "val_loss": v_loss, "val_acc": v_acc,
                     "lr": opt.param_groups[0]["lr"]})
        if (v_acc, -v_loss) > (best[0], -best[1]):
            best, bad = (v_acc, v_loss), 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_logits, best_epoch = logits.astype(np.float32), ep
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    out = {"cfg": cfg, "history": hist, "best_epoch": best_epoch, "val_logits": best_logits, "state": best_state,
           "seconds": time.time() - t0, "params": n_params(model)}
    torch.save(out, path)
    return summarize(out)


def run_many(cfgs, n_jobs=N_JOBS):
    """Train every configuration that is not cached yet and load all of them.

    Full rounds of n_jobs runs train in parallel processes with one thread each. Leftover runs that cannot fill a
    round share the spare threads, so a lone last run does not train on one core while the other cores sit idle."""
    todo = list({run_key(c): c for c in cfgs if not run_path(c).exists()}.values())
    if todo:
        t0 = time.time()
        cut = len(todo) - len(todo) % n_jobs
        for part in (todo[:cut], todo[cut:]):
            if len(part) == 1:
                train_run(part[0], threads=N_JOBS)
            elif part:
                workers = min(n_jobs, len(part))
                Parallel(n_jobs=workers, backend="loky")(delayed(train_run)(c, max(1, N_JOBS // workers))
                                                         for c in part)
        print(f"trained {len(todo)} new run(s) in {(time.time() - t0) / 60:.1f} min")
    return [torch.load(run_path(c), weights_only=False) for c in cfgs]


for m in (40, 64):
    norm_stats(m)                                       # compute once here, before any parallel workers start

# %% [markdown]
# ### Evaluation metrics
#
# * **Accuracy** over the 12 classes is the main metric. **Macro-F1** weights every class equally.
# * **False-accept rate (FAR)**: the share of `_unknown_` and `_silence_` clips that the model labels as a
#   command word. In a real device this is a false trigger.
# * **False-reject rate (FRR)**: the share of command clips that the model labels `_unknown_` or `_silence_`.
# * **Calibration** (mainly for the extension): negative log-likelihood (NLL), Brier score, and expected
#   calibration error (ECE) with 15 equal-width confidence bins.

# %%
def softmax_np(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece_score(conf, correct, n_bins=15):
    """Expected calibration error: bin by confidence, average |accuracy - confidence| weighted by bin size."""
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return sum(abs(correct[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
               for b in range(n_bins) if (bins == b).any())


def evaluate(logits, y, temperature=1.0):
    p = softmax_np(logits / temperature)
    pred, conf = p.argmax(1), p.max(1)
    cmd_true, cmd_pred = y < len(COMMANDS), pred < len(COMMANDS)
    onehot = np.eye(len(CLASSES))[y]
    return {"acc": float((pred == y).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "far": float(cmd_pred[~cmd_true].mean()),
            "frr": float((~cmd_pred[cmd_true]).mean()),
            "nll": float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))),
            "brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
            "ece": float(ece_score(conf, pred == y))}
