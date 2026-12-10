# Study Guide: Evaluating ML for EEG-Based Attention State Classification

*Supplementary material to the report ([`eeg_attention_report.pdf`](eeg_attention_report.pdf)).*

## Contents

1. [How to Use This Guide](#1-how-to-use-this-guide)
2. [The Project in Brief](#2-the-project-in-brief)
3. [EEG Basics](#3-eeg-basics)
4. [Signal Processing](#4-signal-processing)
5. [Features](#5-features)
6. [Testing Models Fairly](#6-testing-models-fairly)
7. [Comparing Each Person to Themselves](#7-comparing-each-person-to-themselves)
8. [The Models](#8-the-models)
9. [Averaging Predictions Over Time](#9-averaging-predictions-over-time)
10. [How the Numbers Build Up](#10-how-the-numbers-build-up)
11. [The Electrode Layout Study](#11-the-electrode-layout-study)
12. [Why Some People Are Harder to Read](#12-why-some-people-are-harder-to-read)
- [Appendix A: Self-Test](#appendix-a-self-test)
- [Appendix B: Glossary](#appendix-b-glossary)

## 1. How to Use This Guide

This guide explains every idea the report relies on, from what an EEG electrode measures to how the models were chosen and tested. It follows the order of the report. The report's Background section gives one-paragraph versions of most of these ideas; this guide goes further, with worked examples.

| Report section | Read in this guide |
|---|---|
| Data Acquisition, Background | Sections 2–4 |
| The Pipeline | Sections 4–5 |
| Phase 1 and Phase 2 | Sections 6–9 |
| Phase 3 (electrode locations) | Section 11 |
| Phase 4 (final results) | Sections 6, 8 and 10 |
| Phase 5 (differences between people) | Section 12 |

The two most important sections are Section 6 (testing models fairly) and Section 11 (the electrode study). Appendix A has a short self-test and Appendix B a glossary.

## 2. The Project in Brief

**Question.** With only what a low-cost 8-electrode, 125 Hz dry EEG helmet (the NeuroPawn) can record, can classical machine learning tell whether someone is focused?

**Data.** The MEMA dataset: 20 people, each doing 4 rounds, each round with one recording of three tasks. Files are named like `Subject7_a3.txt` (person 7, task `a`, round 3).

| Code | Task | Length | Label |
|---|---|---|---|
| `a` | Watch an ML lecture clip, then answer a question | 5 min | focused |
| `r` | Watch a scenery video with relaxing music | 5 min | unfocused |
| `n` | Watch a blank video | 1 min | unfocused |

About 5 of every 11 minutes are focused (46%), so the two classes are nearly balanced. The recordings have 32 channels: 29 EEG electrodes, a reference electrode (CPz) and two eye-movement channels. Because all 29 positions were recorded, any 8-electrode layout can be simulated by keeping 8 columns. That is what makes the electrode study in Phase 3 possible.

**Two situations.**

- **Calibrated user**: train on rounds 1–3, test on the same person's round 4. This mimics a product with a setup session.
- **New user**: train on 19 people, test on the 20th, repeated so everyone is tested once ("leave-one-subject-out").

Round 4 is the test because it was recorded last. Predicting the future is the honest direction: it includes fatigue, drifting electrodes and changes in how people do the tasks.

**Results by phase.**

| | Calibrated | New user |
|---|:-:|:-:|
| Baseline (always guess the more common state) | 55.1% | 52.4% |
| Phase 1: original pipeline | 66.9% | 58.0% |
| Phase 2: method fixed, first layout | 77.2% | 73.7% |
| Phase 4: final layout | 75.1% | 73.0% |

The final layout scores slightly below Phase 2 on purpose; Section 11 explains why.

## 3. EEG Basics

### 3.1 What an electrode measures

When large groups of brain cells fire in sync, their small currents add up to a voltage on the scalp of a few to about 100 millionths of a volt. Each electrode records the difference between itself and the **reference** electrode (CPz here, which is why its column in the data is constant). The skull blurs the signal, so each electrode picks up a broad patch of brain. That blurring is also why a few electrodes can still capture a lot.

### 3.2 Electrode names

Names encode position. The letters give the region: **Fp** forehead, **F** front, **C** centre, **T** side (temporal), **P** top-back (parietal), **O** back (occipital). Combined letters sit in between (FC, CP, TP, FT). Odd numbers are on the left, even numbers on the right, and **z** is the midline. MEMA uses older names for the side electrodes (T3–T6).

![Electrode maps of the final layout and the greedy best 8](results/figures/study_guide/electrode_layouts.png)

*Top view of the head, nose up, left side on the left. (a) Filled: the final layout. Thick rings: the three electrodes of the first layout (Fz, F3, F4, Cz, C4, P3, T6, O1) that are not in the final layout. (b) The 8 electrodes the greedy search picked, mostly on the forehead, beside the eyes and on the sides of the head (Section 11).*

### 3.3 Frequency bands

Any signal can be described as a mix of waves of different speeds, measured in hertz (Hz, cycles per second). The **Fourier transform** measures how strong each speed is. EEG is usually summarized by its power in five bands:

| Band | Range | Linked to |
|---|---|---|
| Delta | 0.5–4 Hz | deep sleep; also eye movements and slow drift |
| Theta | 4–8 Hz | rises at the front midline with concentration; also drowsiness |
| Alpha | 8–13 Hz | at the back of the head, drops when engaged and rises when relaxed |
| Beta | 13–30 Hz | active thinking and alertness; muscle tension at the high end |
| Gamma | 30–45 Hz | easily swamped by jaw and scalp muscle noise |

### 3.4 Signals that are not brain activity

- **Eyes (EOG).** The eyeball acts like a small battery. Moving it or blinking creates large slow voltages, strongest at the forehead and beside the eyes (FP1, FP2, F7, F8). MEMA records horizontal eye movement on two extra channels (HEOL, HEOR); there is no vertical channel, so blinks are only partly captured.
- **Muscles (EMG).** Jaw clenching and scalp tension add fast noise, strongest at the sides of the head.
- **Mains hum and drift.** 50/60 Hz electrical hum (above the 45 Hz cutoff) and slow sweat or electrode drift (below the 0.5 Hz cutoff).

### 3.5 Wet and dry electrodes

MEMA used wet, research-grade electrodes with conductive gel. The NeuroPawn's dry electrodes make worse contact, especially through hair. The easy hairless sites (forehead, temples) are exactly where eye and muscle signals dominate, while the attention sites at the top-back and back of the head are under hair. Every number in the report is therefore a best case for the real helmet.

## 4. Signal Processing

### 4.1 Sampling rate and aliasing

A signal recorded $n$ times per second can only show waves up to $n/2$ Hz (the **Nyquist frequency**). At 125 samples per second that is 62.5 Hz, safely above the 45 Hz the project keeps. Faster waves do not disappear: they show up as fake slower ones (**aliasing**). So simply keeping every 4th sample of the 500 Hz recording would corrupt the bands.

**Decimation** solves this. `scipy.signal.decimate` first applies a low-pass filter that removes everything that would alias (above about 50 Hz), and only then keeps every 4th sample. This imitates the NeuroPawn's 125 Hz and makes everything 4 times smaller.

### 4.2 Band-pass filter

A low-pass filter keeps slow changes, a high-pass keeps fast ones, and a band-pass does both, keeping a range: here 0.5–45 Hz. The project uses a 4th-order **Butterworth** filter, which keeps the passband flat (no ripples in the frequencies you keep); the order sets how sharp the cutoff is. It is run forwards and then backwards (`filtfilt`), so the two time shifts cancel and peaks stay where they were. The cost is that it uses future samples, which a live headset cannot do (a limitation the report lists).

### 4.3 Windows and overlap

Models need fixed-size inputs, so each recording is cut into **windows**: 4 s long (500 samples), starting every 2 s, so neighbouring windows overlap by half. Overlap gives more frequent predictions, but no new information: two overlapping windows share half their samples. It also makes neighbouring windows near-copies, which matters for testing (Section 6.3).

### 4.4 Welch's method

The **power spectrum** says how much power a signal has at each frequency. One Fourier transform of a short noisy window gives a very noisy estimate. **Welch's method** cuts the window into short overlapping segments, computes the spectrum of each, and averages them. Averaging lowers the noise; longer segments give finer frequency detail.

| | Window | Segment | Frequency detail | Segments averaged |
|---|:-:|:-:|:-:|:-:|
| Phase 1 | 1 s | 0.5 s | 2 Hz | about 3 |
| Phase 2 onward | 4 s | 1 s | 1 Hz | about 7 |

With 2 Hz detail, the whole delta band is one or two noisy numbers. With 4 s windows each band gets several 1 Hz bins averaged over about seven segments. This is the physical reason 4 s windows won.

## 5. Features

From each 4 s window the pipeline computes 11 numbers per electrode, so 8 × 11 = 88 features.

**Band powers (5).** Welch's spectrum summed over each band. Power is strongly right-skewed (one person's alpha can be 10 times another's), so the logarithm is taken. That brings it close to normal and stops a few huge windows from dominating.

**Band ratios (3).** Alpha/beta, theta/beta and theta/alpha, which earlier studies link to attention and ADHD. They are computed as differences of logs, $\log\alpha - \log\beta$, which treats doubling and halving symmetrically (+0.69 and −0.69). A linear model could in principle combine the two log powers itself; explicit ratios mainly help tree models, which split on one feature at a time.

**Signal shape (3).**

- Standard deviation (as a log): how large the signal is overall.
- Skewness: how lopsided the values are. One-sided spikes such as blinks make it non-zero.
- Kurtosis: how heavy the tails are, which for EEG means how spiky the window is. Artifacts raise it.

Phase 1 also used each window's mean. After the 0.5 Hz filter every window's mean is about zero, so it carried no information and was dropped.

## 6. Testing Models Fairly

This is the most important idea in the report: **any choice that looks at the test data makes the test score look better than it really is.** That applies to choosing the model, the features, the window length, the settings and the electrodes.

### 6.1 Training, validation and test

- **Training data**: what the model learns from.
- **Validation data**: used to compare options and choose between them.
- **Test data**: used once, at the end, to report a number.

**K-fold cross-validation** reuses the training data for validation: split it into $k$ parts, train on all but one, score the held-out part, rotate, and average.

### 6.2 Why picking by test score inflates results

Phase 1 tried 20 combinations and reported the best round-4 score. Each score is the true skill plus some luck from this particular test set. Picking the maximum picks the combination with the luckiest draw, so the reported number is too high even though no single run cheated. It is like taking an exam 20 times and reporting your best grade. With per-person scores spread about ±10 points, the luck in a 20-person average is a couple of points, about the size of the differences between combinations.

There are four ways test information can leak in:

- **Choosing by test score.** Fixed by choosing with cross-validation only.
- **Preparation steps fitted on test rows** (scaling, feature selection, PCA). Fixed by fitting them inside a scikit-learn `Pipeline` on training folds only.
- **Near-copies in training and validation** (overlapping windows of one recording). Fixed by grouped splits.
- **The same person in training and test** for new users. Fixed by splitting by person.

### 6.3 Grouped cross-validation

Ordinary k-fold shuffles windows. Window 37 and window 38 of one recording share half their samples, so a shuffled split "validates" the model on near-copies of its training data and the score comes out too high. The fix is to keep whole groups together, using the same unit the final test uses.

For calibrated users the groups are rounds ("leave-one-round-out"), with round 4 locked away until the end:

| | Round 1 | Round 2 | Round 3 | Round 4 |
|---|:-:|:-:|:-:|:-:|
| CV fold 1 | validate | train | train | locked |
| CV fold 2 | train | validate | train | locked |
| CV fold 3 | train | train | validate | locked |
| **Final test** | train | train | train | **test** |

For new users the groups are people (`GroupKFold`).

### 6.4 Nested cross-validation

For new users, the model is chosen by cross-validation, and that choice must not see the person being tested. Nested cross-validation uses two loops. Take one outer fold, where person 7 is the test person:

1. Set person 7 aside. Nothing below looks at them.
2. **Inner loop.** Split the other 19 people into 4 groups of about 5. For each of the 55 configurations, train on 3 groups, score the 4th, rotate so each group is scored once, and average.
3. The configuration with the best average wins this fold.
4. Train the winner on all 19 people and score person 7 once.

Repeat with each of the 20 people as the test person and average the 20 test scores. Ordinary k-fold is just the inner loop on its own; nesting adds the outer loop so the test person never influences the choice. Different outer folds can pick different winners; in the final run all 20 picked an ensemble.

![Nested cross-validation grid for one outer fold](results/figures/study_guide/nested_cv.png)

*Nested cross-validation for one outer fold (test person 7). Light: training. Dark: inner validation. Dashed: not used. Bottom row: the chosen configuration is trained on the 19 light people and tested once on person 7 (crossed). The group assignment is illustrative.*

### 6.5 Scores

The **baseline** always predicts the more common class in training: 55.1% for calibrated users and 52.4% for new users. Any model has to beat it.

The other scores are easiest to see on one example: a person's round 4 with 100 windows, 45 focused and 55 unfocused, scored for a lazy model that always says "unfocused" and for a real model.

| | Lazy model | Real model |
|---|:-:|:-:|
| Focused windows called focused | 0 of 45 | 33 of 45 |
| Unfocused windows called unfocused | 55 of 55 | 42 of 55 |
| Windows called focused that really were | – | 33 of 46 |
| **Accuracy** | 55% | 75% |
| **Balanced accuracy** | 50% | 74.8% |
| **Macro F1** | 0.355 | 0.748 |

- **Accuracy** is the share of windows that are right. The lazy model gets 55% without learning anything.
- **Recall** for a class is the share of that class the model finds. Real model: focused recall 33/45 = 73.3%, unfocused recall 42/55 = 76.4%.
- **Balanced accuracy** is the average of the two recalls: (0% + 100%)/2 = 50% for the lazy model and (73.3% + 76.4%)/2 = 74.8% for the real one. Guessing one class always gives exactly 50%, whatever the class sizes.
- **Precision** for a class is the share of the model's guesses for that class that were right. The real model called 46 windows focused and 33 were, so focused precision is 71.7%.
- **F1** combines both: $F_1 = 2PR/(P+R)$. It is only high if precision and recall are both high, and 0 if either is 0. Real model, focused: 2 × 0.717 × 0.733 / (0.717 + 0.733) = 0.725.
- **Macro F1** averages the F1 of the two classes with equal weight. The lazy model's focused F1 of 0 pulls its macro F1 down to 0.355.
- The report gives each score as the **average ± standard deviation over the 20 people**. The standard deviation shows how much people differ, which is a result in itself.

**Balanced class weights.** With `class_weight='balanced'`, a mistake on the rarer class costs more during training: each class gets weight $n / (2 \times \text{its count})$, about 1.09 for focused and 0.93 for unfocused here. Without it, a model can lower its training error just by leaning toward the bigger class.

### 6.6 How the window length was chosen

The 1, 2 and 4 s comparison in Phase 2 used the new setup, not the Phase 1 models. One fixed pipeline was run for every window length: per-person standardization (Section 7), LightGBM with 200 trees, and 5 s averaging (Section 9), scored by cross-validation on rounds 1–3 only. Holding the model fixed means the window length is the only thing that changes. The window was chosen with LightGBM, and another model could prefer a different length, but 4 s won by a clear margin in every column.

## 7. Comparing Each Person to Themselves

EEG strength differs a lot between heads because of skull thickness, hair, electrode contact and anatomy. One person's "relaxed" alpha can be stronger than another's "focused" alpha. A model trained on other people then learns *who* rather than *what state*.

`StandardScaler` rescales each feature to mean 0 and standard deviation 1 using the whole training set. The project does the same *separately for each person*:

$$z = \frac{x - \text{this person's average}}{\text{this person's standard deviation}}$$

After this, +1 means "one standard deviation above this person's own usual level". Which rows may be used to compute the average and spread matters:

- **Calibrated users**: rounds 1–3 only (within cross-validation, only the training rounds). Round 4 is rescaled with those numbers but never contributes to them.
- **New users**: the new person is rescaled with their own numbers. No labels are used, so in a product this would be a short unlabelled setup recording.

On its own this raised new-user accuracy from 57.4% to 61.8%. In the evaluation the new person's average and spread come from all of their data, about 45 minutes; a real setup session would be a few minutes, so the real-world number would be a little lower (a limitation the report lists).

## 8. The Models

Every model here outputs a probability that a window is focused, and a window is called focused if that probability is at least 0.5. Probabilities, not hard labels, are what make ensembles and averaging over time possible.

### 8.1 Bias and variance

A model's error comes from **bias** (too simple to capture the pattern) and **variance** (so flexible that it fits the noise in this particular training set). EEG is noisy and each person has only about 1,000 training windows, so variance is the main enemy. Most settings in the project push models toward being simpler and more stable.

### 8.2 How LDA works

LDA (linear discriminant analysis) is easiest to build up from one feature to many.

**One feature.** Suppose the only feature is alpha power at Pz. The values for unfocused windows form a bell curve, and the values for focused windows form another, shifted lower because alpha drops when people engage. LDA assumes both curves have the *same width*. A new window is labelled by whichever curve is taller at its value. With equal widths and equal priors, that is simply whichever average is closer, so the boundary sits at the midpoint between the two averages.

**Two features.** Now use theta at Fz and theta at F3. These rise and fall together, so each class's cloud is a tilted ellipse rather than a circle. LDA estimates one shared ellipse shape, the **covariance**: how much each feature varies and how strongly the features move together. Distance is then measured in units of that spread, so a step along the long axis of the ellipse counts as small and a step across it counts as large.

![LDA with two tilted class clouds and a straight boundary](results/figures/study_guide/lda.png)

*Two classes with the same tilted shape (solid: unfocused, dashed: focused; inner ellipses at 1 standard deviation, outer at 2). The new window is nearer the unfocused centre in straight-line distance (65 vs. 75 units), but it lies along the focused cloud's long axis: measured in units of spread it is 1.8 from the focused centre and 2.5 from the unfocused one. LDA calls it focused.*

**Why the boundary is straight.** Because both classes share one ellipse shape, the curved parts of the two "how far am I from each centre" formulas cancel when they are subtracted. What remains is a weighted sum of the features:

$$\text{score} = w \cdot x + b, \qquad w = \Sigma^{-1}(\mu_{\text{focused}} - \mu_{\text{unfocused}})$$

where $\mu$ are the class averages and $\Sigma$ is the shared covariance. A positive score means focused, and the probability is an S-shaped (sigmoid) function of the score, the same curve logistic regression uses. With 88 features the boundary is a flat plane instead of a line, but the idea is the same.

**What $\Sigma^{-1}$ does.** Multiplying by the inverse covariance down-weights noisy features and shares weight between features that move together. Theta at F3 and theta at Fz carry largely the same information; a model that treated them as independent would count that evidence twice.

**Compared to Gaussian naive Bayes.** Naive Bayes also fits a bell curve per class, but it assumes all features are independent: its ellipses can only be axis-aligned, never tilted. On EEG features, which are strongly linked across electrodes and bands, that double-counting makes it overconfident. LDA allows the tilt but requires both classes to share it.

**Priors.** LDA's score also includes each class's prior probability, normally taken from the class sizes. `priors=[0.5, 0.5]` treats focused and unfocused as equally likely, LDA's version of balanced class weights.

**Shrinkage.** The covariance of 88 features holds 88 variances and 3,828 pairwise relationships, all estimated from about 1,000 noisy windows per person. Many of those numbers are mostly noise, and inverting a noisy covariance amplifies it. Shrinkage blends the estimate with a much simpler one that keeps the variances but ignores the relationships:

$$\hat\Sigma = (1-\alpha)\,S + \alpha \cdot (\text{average variance}) \cdot I$$

$\alpha = 0$ trusts the raw estimate $S$ completely; $\alpha = 1$ ignores all relationships. The setting `shrinkage='auto'` picks $\alpha$ from the data with the Ledoit-Wolf formula, so there is nothing to tune. This is the same trade of a little bias for much less variance as regularization in logistic regression.

**Why it suits this project.** It trains in milliseconds, has no settings to tune and rarely overfits, and its assumption (two clouds of the same shape) fits log band powers after per-person standardization reasonably well. That made it a strong per-person model and the scoring model for the hundreds of runs in the electrode study.

### 8.3 The other models

- **Logistic regression**: also a weighted sum passed through a sigmoid, fitted directly to the labels with a penalty on large weights. `C` is the inverse of the penalty: `C=0.01` is strongly regularized, `C=1` mildly.
- **KNN**: labels a window by its $k$ nearest training windows. Small $k$ gives jagged boundaries, so the project tried $k$ = 15 and 51. It never won: in 88 dimensions "nearest" is noisy.
- **Random forest**: many decision trees, each trained on a random half of the rows and choosing among random features at each split; averaging them lowers variance. A minimum of 10 windows per leaf stops trees from memorizing noise.
- **LightGBM**: a fast version of gradient boosting. Trees are added one at a time, each correcting the mistakes of the trees before it, with a small learning rate. The number of leaves per tree, random row and feature sampling, and a penalty keep it from overfitting.
- **Soft-voting ensemble**: averages the predicted probabilities of its members.

### 8.4 Linear and tree models make different mistakes

- **Linear models** (LDA, logistic regression) use one weighted sum and one straight boundary. They are smooth and stable, so they carry over well to new people. But they cannot express bends, thresholds or "this only matters when that is high".
- **Tree models** (random forest, LightGBM) cut the data into boxes with yes/no thresholds. They capture bends and interactions, but their boundaries are jagged and can latch onto quirks of the training people.

Because their errors land on different windows, averaging their probabilities fixes some of them. If LDA says 0.80 focused and LightGBM, unsure, says 0.45, the average of 0.625 still lands on the right side. That is why an ensemble won every outer fold for new users and added 1.4 points.

### 8.5 Feature selection

Phase 1 compared five ways of choosing features: all of them; ANOVA (keep features whose averages differ most between classes); random-forest importance (keep features the forest relies on most); correlation with the label; and PCA (combine features into fewer uncorrelated components that keep 95% of the variance, without looking at labels). In Phase 2 these were refitted on every training fold inside a `Pipeline`, and keeping all 88 features won everywhere. With regularized models 88 features is not too many, and choosing features from noisy labels throws away weak but useful signals. Several extra feature types from EEG papers also did not help.

### 8.6 Training pool

For calibrated users, cross-validation also compared training on *only that person* with one *pooled* model trained on rounds 1–3 of all 20 people (each standardized against themselves). The pooled LightGBM with 500 trees won narrowly (71.7% vs. 71.5%). It is still a fair calibrated-user test, since nobody's round 4 is ever used for training.

## 9. Averaging Predictions Over Time

A person's state lasts minutes, but each 4 s window is a noisy guess. The report averages each window's predicted probability with those of the previous windows of the same recording:

$$\bar p_t = \tfrac{1}{3}\,(p_t + p_{t-1} + p_{t-2})$$

Three windows, one every 2 s, cover about 5 s of predictions.

![Overlapping windows averaged for one decision](results/figures/study_guide/smoothing.png)

*4 s windows starting every 2 s. The three dark windows are averaged for the prediction at 20 s.*

- It only looks backward, so it would also work live.
- It restarts at each recording, so it never blends a relaxed recording into an attentive one.
- The 5 s length was fixed in advance. The report's appendix shows longer averaging would score higher on the test set, but choosing it from that curve would be tuning on the test data.

It adds about 4–5 points in both situations. Two caveats: the averaged decision actually looks at about 8 s of EEG, so a live system reacts with a few seconds' delay; and in this dataset the label never changes within a 1–5 minute recording, which is the best case for averaging.

## 10. How the Numbers Build Up

The report's numbers come from different steps, each measured differently. For example, Phase 2 shows 68.5% and 70.6% for 4 s windows (Table 1 of the report) but 77.2% as the final result. Here is the same chain for the final layout, for calibrated users, from the saved results:

| Step | Score | What changed |
|---|:-:|---|
| Single 4 s window, fixed LightGBM (CV) | 66.7% | |
| + 5 s averaging (CV) | 68.9% | averaging (Section 9) |
| + best of 55 configurations (CV) | 71.7% | better model (Section 8) |
| Final test on round 4 | **75.1%** | different measurement |

The last step is not a model change. Cross-validation and the test measure different things:

1. **More training data.** In cross-validation each model trains on only 2 rounds, because the third is being validated. The final model trains on all 3.
2. **Cross-validation includes the hardest round.** People are still settling in during round 1. With a per-person LDA trained on the other three rounds, held-out accuracy was 69.9% for round 1, 74.0% for round 2, 77.9% for round 3 and 73.7% for round 4. The cross-validation average includes predicting round 1; the test is only round 4.
3. **Chance.** Per-person scores spread about ±10 points, so a 20-person average itself moves by about ±2.4 points.

This is how the method is meant to work: cross-validation is only used to *choose*, and round 4 is the one-time final measurement. It was never used to choose anything, so 75.1% is a fair number even though it is higher than the cross-validation scores.

## 11. The Electrode Layout Study

The NeuroPawn's electrodes can be moved, so where to put 8 of them is a choice that can be tested. The main lesson of this part is about **confounds**.

### 11.1 Searching

There are 4,292,145 ways to choose 8 of 29 electrodes, too many to test. The **greedy** search starts with none and repeatedly adds the electrode that most improves the cross-validation score on rounds 1–3, up to 16. That takes about 340 evaluations. It is not guaranteed to find the best set, but it is a reasonable shortcut. The score is the average of a calibrated-user and a new-user cross-validation, both with LDA because it is fast enough to run hundreds of times.

### 11.2 Comparing with random layouts

To judge whether a layout is good or just average, 300 random 8-electrode layouts are scored the same way. The attention layout with C3/C4 beats 19% of them and the final layout 61%. The greedy set looks best, but it was chosen using this same score, so its position is optimistic (the same problem as in Section 6.2).

### 11.3 Testing on round 4 with the Wilcoxon test

The named layouts are then tested on round 4, which the search never saw, and each is compared to the attention layout with a **Wilcoxon signed-rank test**. Here is how it works on 5 people:

| Person | Layout A | Layout B | B − A | Rank of \|B − A\| |
|:-:|:-:|:-:|:-:|:-:|
| 1 | 70% | 74% | +4 | 3 |
| 2 | 80% | 81% | +1 | 1 |
| 3 | 65% | 63% | −2 | 2 |
| 4 | 60% | 69% | +9 | 5 |
| 5 | 75% | 81% | +6 | 4 |

1. For each person, subtract: accuracy with layout B minus accuracy with layout A. Drop zero differences.
2. Rank the differences by size, ignoring the sign.
3. Add up the ranks of the positive differences (3 + 1 + 5 + 4 = 13) and of the negative ones (2).
4. If the layouts were really equal, each difference would be as likely positive as negative, and the two sums would be similar. The p-value is the chance of an imbalance at least this large if that were true.

It is **paired**: each person is compared with themselves, which cancels out the large differences between people. It uses **ranks**, so one extreme person cannot dominate and no normal distribution is assumed. It is the paired version of the Mann-Whitney U test, which compares two separate groups.

### 11.4 The confound

A **confound** is something that differs between the classes along with the thing you care about. The greedy search picked T6, FP2, T3, TP8 and F7: forehead, eye-adjacent and side-of-head sites (map (b) in Section 3.2). The reason lies in the tasks:

- The attentive task is a lecture with slides and speech; the relaxed task is scenery with music.
- Reading slides moves the eyes, which shows up at the forehead and beside the eyes. The two eye channels alone score 63–66%.
- Speech and music are processed by the hearing areas under the side electrodes.

So those sites partly detect *which video is playing*, not *how focused* the person is. A model that relies on them scores well on this dataset but would fail in real use, where focus and video are not tied together.

### 11.5 Removing the eye signal

To test this, the eye signal is removed from every EEG channel. For each recording, a linear regression predicts each EEG channel from the two eye channels, and only what the eyes cannot explain (the residual) is kept. After that, the greedy set's lead over the attention layout roughly halves and could be due to chance (Wilcoxon p ≈ 0.11, compared with p ≈ 0.002 before). The final layout barely changes. Two limits: blinks are only partly removed because there is no vertical eye channel, and the regression can also remove some real brain signal that happens to match the eye channels.

### 11.6 The decision

The report only considers research-backed attention sites and lets cross-validation choose among them. Moving C3/C4 (over the movement area of the brain) to P3/P4 (part of the attention network) won in both situations and held up on round 4. The resulting final layout covers front-midline theta, the top-back attention network and back-of-head alpha.

The first layout, with T6, scored higher, so this choice rests on a scientific judgment (side and eye sites measure the stimulus) and not on scores alone. No layout fully escapes the confound either: the back-of-head sites O1 and O2 also see two different videos. Only a different experiment, with the same video and different attention instructions, could fully separate attention from the stimulus.

## 12. Why Some People Are Harder to Read

Accuracy ranges from 57% to 95% for calibrated users and from 53% to 91% for new users. Phase 5 measures several properties for each person and checks which ones track accuracy.

- **Signal strength.** For each feature, Cohen's $d$ measures how far apart the focused and unfocused averages are, in units of standard deviation:

  $$d = \frac{\text{mean}_{\text{focused}} - \text{mean}_{\text{unfocused}}}{\text{pooled standard deviation}}$$

  Signal strength is the average size of $d$ over a person's 10 most different features.
- **Typicality.** The correlation between a person's 88 values of $d$ and the average of the other 19 people's. Low means their "focus signature" is unusual.
- **Pattern stability.** The correlation between a person's $d$ values in rounds 1–3 and in round 4.
- **Noise bursts.** The share of windows whose size is more than 3 robust standard deviations above the person's median. "Robust" means the spread is measured with the median absolute deviation, so the bursts being counted do not inflate the yardstick.

**Spearman correlation** measures whether these track accuracy:

1. Rank the 20 people by the property, for example signal strength, from 1 to 20.
2. Rank the same people by accuracy.
3. Compute ordinary Pearson $r$ on the two columns of ranks.

$\rho = 1$ means the two orders match exactly; 0 means no relationship. It asks "when one goes up, does the other tend to go up?" without needing a straight-line relationship, and one unusual person can move it by only a few ranks, which matters with 20 people.

Spearman ρ between each property and accuracy:

| Property | Calibrated | New user |
|---|:-:|:-:|
| Signal strength | **0.81** | 0.70 |
| Typicality | 0.36 | **0.71** |
| Pattern stability | 0.58 | 0.38 |
| Noise bursts | 0.03 | 0.23 |
| Muscle (gamma) share | 0.23 | 0.25 |

For some people the two states simply look alike. Unusual people can be read after calibration but not as new users, because the crowd's pattern does not fit them. For a few, the pattern changes between rounds. Noise was not the explanation. With 20 people these are hints, not proof.

## Appendix A: Self-Test

1. Why can't you just keep every 4th sample to go from 500 to 125 Hz?
2. Why did 4 s windows beat 1 s windows?
3. Why is picking the best of 20 combinations by test score a problem, even if no single run cheated?
4. Why not use plain k-fold cross-validation over all windows?
5. In nested cross-validation, what does the inner loop decide and what does the outer loop measure?
6. A model scores 55% accuracy and 50% balanced accuracy. What is it probably doing?
7. Is standardizing a new user with their own average and spread a form of leakage?
8. Why does LDA draw a straight boundary, and how does it differ from Gaussian naive Bayes?
9. Why can an average of LDA and LightGBM beat both?
10. Why is the final test score higher than the cross-validation score?
11. Why did the greedy search pick side and forehead electrodes, and why were they not used?
12. Why a paired Wilcoxon test rather than comparing the two averages?

<details>
<summary><b>Answers</b></summary>

1. Waves between 62.5 and 250 Hz would alias into the 0–62.5 Hz range and corrupt the bands. Decimation filters them out first.
2. 4 s windows give 1 Hz frequency detail averaged over about 7 segments, against 2 Hz from about 3 segments. Slow bands like delta and theta are measured much more reliably.
3. The maximum of noisy scores is biased upward. Choosing is a form of fitting, so it must use validation data, not test data.
4. Neighbouring windows overlap and are near-copies. They would land in both training and validation and inflate the score. Splitting by round or by person avoids this.
5. The inner loop, using only the 19 training people, decides which configuration to use. The outer loop measures how well that whole procedure works on a person it never saw.
6. Always guessing the bigger class: 100% recall on one class and 0% on the other average to exactly 50%.
7. No labels are used, so it is an unlabelled setup step, not label leakage. It is mildly optimistic because it uses all of the person's data instead of a short recording.
8. Both classes share one ellipse shape, so the curved terms cancel and the score is a weighted sum. Naive Bayes assumes features are independent (axis-aligned shapes) and double-counts linked features; LDA allows the tilt.
9. Linear and tree models make different mistakes, so averaging their probabilities cancels some errors.
10. The final model trains on 3 rounds instead of 2, cross-validation includes the hardest round (round 1), and a 20-person average moves by a couple of points by chance.
11. They pick up eye movements (reading slides) and hearing (speech vs. music), which identify the video rather than attention. After removing the eye signal, their advantage could be due to chance.
12. The same 20 people are scored under both layouts. Comparing each person with themselves removes the large differences between people, and ranks avoid assuming a normal distribution.

</details>

## Appendix B: Glossary

| Term | Meaning |
|---|---|
| Aliasing | Fast waves appearing as fake slow ones after sampling too slowly. |
| Balanced accuracy | The average recall of the two classes; 50% is chance. |
| Band power | How much of the signal falls in one frequency band. |
| Bias and variance | Error from a model being too simple, and from it being too sensitive to the particular training data. |
| Cohen's *d* | The difference of two averages in units of standard deviation. |
| Confound | Something that differs between classes along with the thing you want to measure. |
| Covariance | How much features vary and how strongly they move together. |
| Cross-validation | Rotating which part of the training data is held out for scoring. |
| Decimation | Low-pass filtering, then keeping every *n*-th sample. |
| EOG / EMG | Electrical signals from the eyes / muscles. |
| Grouped cross-validation | Cross-validation that keeps whole rounds or people on one side of each split. |
| Leakage | Test or validation information influencing training or choices. |
| Nested cross-validation | An inner cross-validation that chooses the model inside each fold of an outer one that measures performance. |
| Nyquist frequency | Half the sampling rate; the fastest wave that can be represented. |
| Precision / recall | Share of a class's guesses that are right / share of a class that is found. |
| Reference electrode | The electrode all others are measured against (CPz). |
| Shrinkage | Pulling a noisy estimate toward a simpler one to make it more stable. |
| Soft voting | Averaging the predicted probabilities of several models. |
| Spearman's ρ | Pearson's correlation computed on ranks. |
| Welch's method | Estimating the power spectrum by averaging over overlapping segments. |
| Wilcoxon signed-rank test | A rank-based test for paired differences. |
| z-score | (x − average) / standard deviation. |
