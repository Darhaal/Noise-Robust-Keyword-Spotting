# %% [markdown]
# ## 11. Conclusions
#
# **Keyword spotting.** The final residual CNN reaches 97.1% test accuracy on the 12-class task (±0.1 over 3
# seeds), with a false-alarm rate of 3.4% and a false-reject rate of 0.9%. It beats the CRNN by 1.5 points (95%
# speaker-bootstrap interval 1.0 to 2.0) with fewer parameters (75k against 98k). The MLP sees the same log-mel
# input and reaches 84.0%, and logistic regression on MFCC statistics reaches 58.0%. The MLP keeps its own training
# settings, so the gap of 13 points comes from the model and its training rather than from the input features.
#
# **Tuning.** Controlled tuning raised validation accuracy from 93.1% to 96.6%. Most of it, about 85%, came from the
# first group: width 32, 4 blocks, SiLU, and per-utterance normalization moved the base from 93.1% to 96.0%. The
# optimization group added 0.4 points (SGD with Nesterov momentum at a learning rate of 0.05, batch 64), and the
# regularization group added 0.1 points. In that last group, weight decay, SpecAugment, and label smoothing each
# added 0.2 to 0.3 points alone but only 0.1 together, so their gains do not add up.
#
# **Ablations.** Two ablations question parts of the final design. Without residual connections, test accuracy
# rises by 0.2 points (95% interval 0.05 to 0.4), so at 4 blocks the skip connections do not help. Without
# SpecAugment, accuracy changes by 0.1 points, inside the noise, although SpecAugment passed the adoption rule on
# validation. With gains this small, a one-standard-deviation rule over 3 seeds is a weak filter.
#
# **Extension: confident and wrong.** A clean-trained CNN stays confident and wrong under noise, and calibrating it
# on clean data makes this worse. Temperature scaling on clean validation data makes the model almost perfectly
# calibrated on clean audio (ECE 0.007). Under noise its confidence falls far more slowly than its accuracy. On the
# seen noise types at 0 dB, its accuracy drops to 44.9% while its mean
# confidence is 78.4%. At −5 dB, accuracy falls further to 19.3%, but confidence rises to 85.4%. The errors are not
# random. The `_silence_` class is trained on the seen noise types, and the clean CNN labels 66–76% of the speech
# clips in the exercise bike, the running tap, and white noise as `_silence_` at 0 dB, and 97–99% at −5 dB. For a
# keyword spotter, these are missed commands that the model is sure about.
#
# Neither recalibration nor ensembling fixes this. A temperature fitted on noisy validation data lowers ECE on the
# seen types at 0 dB (0.35 to 0.28) but raises it on the unseen types (0.066 to 0.103), because one temperature has
# to serve clean and noisy inputs at once. An ensemble of 5 clean CNNs with the same temperature scaling is the most
# accurate model on clean audio (97.5%) but even more overconfident on the seen types under noise (41.8% accuracy
# at 79.3% confidence at 0 dB).
#
# Noise-aware training fixes accuracy and confidence together. With 80% of the training speech mixed with seen
# noise, the CNN keeps 89.4% accuracy at 0 dB on the seen types and 87.2% on the unseen ones, and its mean
# confidence stays within 2 points of its accuracy. At −5 dB on the seen types the gap is still only 3.3 points
# (81.4% accuracy, 84.6% confidence). The cost is 1.2 points of clean accuracy (95.9% against 97.1%). An ensemble
# of 5 noise-aware CNNs has the lowest ECE at 0 dB, 0.033 on the seen types and 0.041 on the unseen ones, and the
# lowest AURC in all four conditions of the risk-coverage table.
#
# Label smoothing, adopted in tuning for a small gain in accuracy, has a side effect here. It makes every raw model
# underconfident on clean audio (mean confidence 86.1% at 97.1% accuracy, fitted temperatures between 0.53 and
# 0.58), so every comparison in this section depends on temperature scaling.
#
# **Seen and unseen noise.** The seen/unseen split mixes novelty with the design of the `_silence_` class. For the
# clean CNN at 0 dB, the unseen types are easier than the seen ones (73.3% against 44.9%), because speech in a seen
# noise type sounds like the noise that `_silence_` was trained on. The exercise bike, the running tap, and white
# noise cut its accuracy to 29–36%, while pink noise, also a steady broadband hiss, leaves 83.3%. The dishes
# recording is the exception among the seen types (79.8% accuracy, 7% of speech labeled `_silence_`). The
# noise-aware CNN shows the real cost of novelty, with 89.4% on the seen types against 87.2% on the unseen ones. The cat
# recording is its hardest type (83.8%), and pink noise, unseen but also a steady hiss like white noise, is among
# its easiest (90.5%).
#
# ## 12. Limitations, unsuccessful approaches, and future work
#
# **Limitations**
#
# * **Task.** The study uses one dataset, one language, and 1-second clips with the word already cut out. A
#   deployed keyword spotter runs on a continuous stream and has to find the word as well.
# * **Noise.** There are six noise recordings of 60 to 95 seconds each. Every test crop comes from the last 20% of
#   its recording (12 to 19 seconds), and the unseen group has only 2 types, so the conclusions about novelty rest
#   on 2 recordings.
# * **Silence class.** `_silence_` is built from the seen noise types, so here "seen noise" also means "noise the
#   model has learned to call silence". A silence class built from other recordings would change the seen results.
# * **SNR.** The SNR uses the power of the whole padded clip, pauses included. During the word itself the local SNR
#   is higher than the nominal value, so the dB scale here is not comparable to studies that measure SNR over
#   speech only.
# * **Tuning.** Screening used one seed, and adoption used a one-standard-deviation rule over 3 seeds. The ablations
#   show that this rule can admit changes worth nothing. The whole study took about 37 hours on a 4-core laptop
#   CPU, which ruled out more seeds.
# * **Cost.** An ensemble needs 5 forward passes. The single noise-aware CNN gets most of the ensemble's benefit
#   at a fifth of the cost.
#
# **Unsuccessful approaches.** Every rejected tuning variant stays in the tables of Section 7. The clearest failures
# were 64 mel bands, 2 residual blocks, Kaiming initialization, and a constant learning rate, each of which lost more
# than one point of validation accuracy. Time shift plus SpecAugment together was worse than either alone, and
# dropout of 0.2 passed screening but not confirmation. Among the architectures, the CRNN lost to the simpler ResCNN,
# and the residual connections did not help at 4 blocks. In the extension, a temperature fitted on noisy validation
# data and an ensemble of clean models both failed to keep the confidence honest under noise.
#
# **Future work**
#
# * **Noise-dependent temperature.** A temperature that depends on an estimate of the noise level might fix the
#   clean CNN without retraining.
# * **A separate silence source.** Building `_silence_` from recordings that are never used to corrupt speech would
#   separate novelty from the silence effect.
# * **More noise.** A larger noise collection with many unseen types would test generalization properly.
# * **Streaming evaluation.** Running the model on continuous audio would measure false triggers per hour, the
#   number that matters on a device.
