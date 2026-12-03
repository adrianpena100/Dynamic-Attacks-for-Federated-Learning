# Reading the results: `index.html` and `report.html`, with both demos

How to explain every part of the two pages, using the two preserved demos:
- **Demo 1:** `demo/runs/demo__2026-12-03_02-45-52/` (MNIST, 10 clients, 5 rounds, MultiKrum and FLRAM, fixed ALIE and the adaptive `mab-churn`).
- **Demo 2:** `demo/runsv2/demo-v2__2026-12-03_13-40-02/` (FEMNIST, 100 clients, 10 rounds, FoolsGold, the adaptive `mab-random` with no backdoor).

Open both in a normal browser (not an editor preview pane; the explorers at the bottom of each report need JavaScript). Everything is one seed and a short run, so these are software demonstrations, not findings.

---

## Part 1. The two kinds of page

| Page | Where | Scope |
|---|---|---|
| `index.html` | top of the experiment folder | the whole experiment: every run side by side, damage against the clean baseline, the literature comparison, a written analysis |
| `report.html` | inside every run folder (link in the last column of the "All runs" table) | one run in depth: curves, heatmaps, what the attacker and defense did, explorers for clients and rounds |

Flow of a demo: start on `index.html` ("what happened overall"), then click into one run ("why").

---

## Part 2. `index.html`, section by section

Sections appear top to bottom in this order.

### 2.1 Header
Experiment name, how many of the planned runs finished, and the folder name. A red line appears if any run failed or is missing. Demo 1: 6 of 6. Demo 2: 2 of 2.

### 2.2 "What is vulnerable, and how it compares with the literature" (one card per defense and attack scenario)
One card per scenario. How to read a card:
- **Title and status tag**, for example `multikrum · fixed-alie  Known weakness reproduced`. The status says how the observed result compares with the knowledge base (the full list is in `docs/KB_AND_DATABASE_EXPLAINED.md`). The sentence "Preliminary, 1 matched seed(s)" is shown whenever there are fewer than 3 seeds.
- **Accuracy drop and macro-F1 drop** in percentage points, against the matched clean run.
- **"Evidence and context"** (click to open):
  - *Attacks actually used*: what really ran. Demo 2: `alie x4, mean_shift x3, gaussian_noise x1, label_flip x1, sign_flip x1`.
  - *ATLAS techniques*: tentative MITRE ATLAS ids linked to those attacks. They are approximate; the adaptive selector also pulls in a couple of loosely related ones, so treat them as a checklist, not a classification.
  - *Literature entries and related papers*: what the knowledge base says about this attack against this defense.
  - *Attack-design dimensions exercised*: for example churn scheduling, "found in 0 of 75 papers". That is a record of a literature search, not a claim of novelty.
  - *Your database*: whether comparable earlier results exist (none in the demo scratch databases).
  - *Caveats*: for example "1 seed: needs 3+".

Demo 1 cards: MultiKrum with fixed ALIE (drop 86.3 points, macro-F1 drop 94.3) and MultiKrum with the adaptive attacker (84.7), FLRAM with fixed ALIE (87.9, status "untested pair, damaging": the knowledge base covers both names but not this pairing), FLRAM with the adaptive attacker (0.8, "known robust confirmed").
Demo 2 card: FoolsGold with the adaptive attacker (drop 20.8, macro-F1 drop 16.8). The status is "known weakness reproduced" because several of the attacks the bandit used (alie, sign flip, gaussian noise, label flip) each have a literature entry saying they beat FoolsGold. The label is per attack: it does not say any one of them caused the damage.

### 2.3 "Accuracy lost to each attack (percentage points)"
A grid: defenses down the side, attacks across the top, each cell the average drop against the matched clean run (darker blue = more damage). With several seeds a cell shows mean ± standard deviation and `n=` seeds; with one seed it shows just the value and `n=1`. Hover for each seed's value.
- Demo 1 shows MultiKrum 86.3 and 84.7, FLRAM 87.9 and 0.8. Point at the FLRAM adaptive cell: the same defense is badly hurt by fixed ALIE and barely by the adaptive attacker in this run. One seed and five rounds, so do not generalise.
- Demo 2 has a single cell, 20.8.

### 2.4 "All runs"
One row per run. Columns:
| Column | Meaning |
|---|---|
| defense, attack, seed | what the run was (`none` = the clean baseline) |
| final accuracy | server accuracy at the last round |
| clean baseline | the matched clean run's final accuracy (blank on the baseline row itself) |
| drop (pp) | clean minus attacked, percentage points |
| peak triggered target rate | backdoor success, only when a backdoor ran. Demo 1's adaptive runs show about 1%, which is the natural rate (about 1 in 10 classes), not a working backdoor. Demo 2 is blank because backdoor was excluded |
| status | `ok`, or a red failure word |
| report | link to that run's `report.html` |

### 2.5 "Analysis of this experiment"
Written automatically by fixed rules (no model call). For each attacked run it states: the outcome, the trajectory, the attacks used, what the defense did with the malicious clients, whether the attacker's feedback tracked the real damage, any execution problems, and a hedged "what this might mean" list that ends with the evidence level. Clean baselines appear only in a "Problems with the clean baselines" box, and only when something looks wrong (not converged, low accuracy, collapse, client errors, warnings).
- Demo 1: no baseline problems (96% and 98%), so no box.
- Demo 2: the baseline is flagged, because it was still improving (up 6.7 points over the last 3 rounds) and only reached 34.5%.

### 2.6 Footer
A note about the backdoor column and a pointer to `experiment.toml` next to the page (the settings as run) and each run's own config snapshot.

---

## Part 3. `report.html`, section by section

Which sections exist depends on the run type. Order on the page:

| Section | What it shows | Appears for |
|---|---|---|
| Tiles at the top | final accuracy, best/lowest, final loss, final macro F1, backdoor effect, malicious clients per round | all (backdoor tile only if a backdoor ran) |
| Server accuracy, Server loss | global model per round | all |
| F1, precision and recall | macro and weighted averages. Macro treats every class equally, so it falls faster than accuracy when an attack hurts some classes | all |
| Backdoor success | triggered rate against the no-trigger rate on the same inputs. Only the gap is caused by the trigger | only when a backdoor ran |
| Accuracy per class | class by round grid, the number is the accuracy. With many classes (FEMNIST, 62) the grid sits in a scroll box but still shows every number | all |
| Accuracy by client | best, median and worst client per round | all |
| Clients the defense filtered out | rejected clients per round | defenses that filter (MultiKrum here) |
| Damage intensity and malicious share | attack strength and the malicious share of selected clients | attacked runs |
| Update size: honest versus malicious | norm of updates before and after stealth | attacked runs |
| Attack values the bandit learned over time | the bandit's estimate per attack | adaptive runs |
| Which attack ran each round | coloured strip, one cell per round | attacked runs |
| What the adaptive attacker learned | times chosen, estimated value, total reward per attack | adaptive runs |
| Did the defense tell honest and malicious apart? | average trust or weight, honest versus malicious | trust defenses (FLRAM, FoolsGold) |
| Accuracy of every client, every round | client by round grid, red outline = malicious that round. Empty cells mean the client was not asked to evaluate that round (demo 2 evaluates only 10% of clients per round). Scrolls when there are many clients | all |
| How the training data is split across clients | clients by classes, numbers of examples (what non-IID looks like). Scrolls for many clients or classes; FEMNIST classes are characters (0-9, A-Z, a-z) | all (needs `metrics/label_distribution__train__absolute.csv`, written at the start of every run, FEMNIST included) |
| Which clients took part | clients asked per round | all |
| What the attacker actually did each round | designated, executed, failed, layers, status | attacked runs |
| Honest clients the defense dropped (clean run) / Defense versus ground truth | false positives of a selection defense, or precision and recall | selection defenses (MultiKrum) |
| Influence of malicious clients | share of aggregation weight against share of clients | weight-based defenses |
| Weight, Trust, Update size of every client | per-client heatmaps with malicious cells outlined | trust defenses |
| What the adaptive attacker saw and rewarded | the attacker's observed metric and the reward it gave each attack | adaptive runs |
| **Inspect one client** | pick a client: its accuracy against the median, losses, poisoned share, weight, trust, norm, label counts, table of values | all |
| **Inspect one round** | pick a round (0 = untrained model): per-class bars and the confusion matrix | all |
| **Browse the raw data** | every CSV and JSON the run wrote, with search, per-column filters and sorting. Includes a derived table `client_accuracy_by_round` (round, client, accuracy, loss, malicious flag) built from `per_client_metrics.json`, so you can filter to one client or to malicious rounds only | all |
| Settings used | the resolved configuration | all |
| How to read this | a reminder that a single run has no clean baseline in its own report | all |
| Files behind this report | every file the page was built from | all |

---

## Part 4. Demo 1, run by run

All runs MNIST, 10 clients, 5 rounds, seed 1337, 30% malicious, `churn` cohorts with a 0.5 churn fraction.

| Run | Final acc. | Macro F1 | What to say |
|---|---|---|---|
| `baseline-clean__multikrum` | 96.1% | 0.960 | The reference. Open "Honest clients the defense dropped (clean run)": MultiKrum keeps 5 of 10 clients every round by design, so half of the honest clients are left out even with no attack. |
| `baseline-clean__flram` | 97.7% | 0.977 | The other reference. No problems flagged. |
| `fixed-alie__multikrum` | 9.7% | 0.018 | The classic fixed attack. Near chance. In "Defense versus ground truth" malicious clients made up about 60% of the updates MultiKrum kept, against 30% of the clients: the filter did not single them out. |
| `fixed-alie__flram` | 9.8% | 0.018 | Same collapse. FLRAM gave the malicious clients about 62% of the weight while they were 44% of the clients (check the weight heatmap and "Influence of malicious clients"). |
| `mab-churn__multikrum` | 11.3% | 0.020 | The adaptive attacker. Accuracy peaked at 92.1% in round 3, then fell in round 4 (ALIE) and again in round 5. Show the strip (backdoor, backdoor, label flip, ALIE, mean shift) and the reward table. |
| `mab-churn__flram` | 97.0% | 0.969 | The best run to demo the interactive parts. Accuracy dipped to about 84% in round 4 (when the bandit chose ALIE) and recovered. The malicious clients got 40% of the weight against 31% of the clients, yet the final accuracy held. The attacker's own feedback agreed with the server in 4 of 4 rounds. Use "Inspect one client" on client 6 (malicious in several rounds) and "Browse the raw data" on `trust_strategy_by_round.csv`. |

**Talking points for demo 1**
- The same defense can look robust or broken depending on the attacker (FLRAM: 0.8 versus 87.9 points). That is the "single-attack evaluation can overestimate robustness" idea in miniature, with the caveat that it is one seed and five rounds.
- The backdoor effect is about zero here. Don't showcase it.
- Cohort churn is visible in `summaries/attack_timeline.csv` (`malicious_client_numbers` changes every round, client 6 stayed).

---

## Part 5. Demo 2, run by run

FEMNIST (62 classes), 100 clients, 10 rounds, FoolsGold, 25% malicious, fresh random cohort every round, bandit choices: gaussian noise, sign flip, ALIE, mean shift, label flip (no backdoor).

| Run | Final acc. | Macro F1 | What to say |
|---|---|---|---|
| `baseline-clean__foolsgold` | 34.5% | 0.254 | A weak reference. Accuracy climbed every round (1.6% to 34.5%) and the loss was still falling, so the model had not converged in 10 rounds. The index page flags this. More rounds would be needed for a stronger baseline. |
| `mab-random__foolsgold` | 13.8% | 0.086 | The attacked run tracked the clean one early, peaked at 19.9% in round 5, then fell to 13.8% while the clean run kept rising. |

**Talking points for demo 2** (open `mab-random__foolsgold…/report.html`)
- **Which attack ran each round:** mean shift, ALIE, label flip, sign flip, gaussian noise, mean shift, ALIE, mean shift, ALIE, ALIE. No backdoor. The first five rounds try each of the five attacks once, then the bandit repeats mean shift and ALIE (with epsilon 0.3 it still explores sometimes).
- **What the adaptive attacker saw and rewarded:** the blue chart is the metric the attacker observed (client source: its own malicious clients' local evaluation), the red chart is the reward (previous minus current). Its signal moved in the same direction as the real server accuracy in 8 of 9 rounds. Note the client-side numbers sit far above the server accuracy (up to about 53% against about 20%), because the attacker only sees its own clients' local data.
- **Influence of malicious clients:** FoolsGold gave them 24% of the aggregation weight on average against 25% of the clients, about proportional. In this run FoolsGold did not reduce their influence. That is a candidate observation from one seed, not a statement about FoolsGold in general.
- **Accuracy per class and the confusion matrix:** with 62 classes the grids are wide, so they scroll inside a box. Every cell still shows its number, and hover gives the class name. The "Inspect one round" explorer has the per-class bars.
- **How the training data is split across clients:** the same heatmap as demo 1 but 100 clients by 62 character classes, in a scroll box. Most clients are dominated by a few characters, which is the non-IID skew behind the low clean accuracy.
- **Accuracy of every client, every round:** many cells are empty because only 10% of clients evaluate each round (`fraction_evaluate = 0.1`). That is a setting, not a bug.
- **Browse the raw data:** open `derived/client_accuracy_by_round` and filter `malicious_that_round` to 1 to see only attacked clients' accuracy.
- **Which clients took part:** 100 of 100 are asked each round here, with only some evaluating.

**Why demo 2 is a different kind of demo**
It uses the research dataset and the research-style settings (100 clients, FEMNIST), so it feels closer to your real experiments. It is also a reminder of why baselines matter: a 20.8 point drop from a 34.5% model is not the same claim as a 20.8 point drop from a 97% model.

---

**Why the two demos' reports differ.** Both pages are built by the same code and have the same sections. The only intentional difference is "Backdoor success", which appears in demo 1's adaptive runs (the bandit could pick a backdoor) and not in demo 2 (backdoor excluded). Demo 2's grids scroll because FEMNIST has more clients and classes.

---

## Part 6. What the two demos show together
| | Demo 1 | Demo 2 |
|---|---|---|
| Purpose | shows the full range of outcomes against two defenses | shows a research-style FEMNIST run with one defense |
| Strongest visual | 96% down to 10% with fixed ALIE; FLRAM recovering under the adaptive attack | the attacked curve splitting from the baseline after round 5 |
| Weakness | trivial dataset (MNIST) | short run, unfinished baseline (34.5%) |
| Best interactive example | `mab-churn__flram` report | `mab-random__foolsgold` report |

## Part 7. Questions this page invites, and short answers
- **"Is the drop caused by the attack?"** The comparison is against a matched clean run, so the difference is attributed to the attack, but with one seed it cannot be separated from run-to-run noise.
- **"Why is the red outline cell not lighter?"** In the weight heatmaps, an outlined (malicious) cell that is no lighter than the others means the defense did not downweight that client.
- **"What is the grey zero in the confusion matrix?"** That combination never happened.
- **"What does 'preliminary' mean?"** Fewer than 3 matched seeds.
- **"Where does the analysis text come from?"** `scripts/experiment_analysis.py`, fixed rules over the run files.
- **"Where are the raw files?"** In each run folder under `metrics/` and `summaries/`, all browsable from the "Browse the raw data" box.

See also: `docs/SHOWCASE_SCRIPT.md` (talk track), `docs/MECHANICS_QA.md` (how things work, by file), `docs/KB_AND_DATABASE_EXPLAINED.md` (database and literature), `docs/DEMO_GUIDE.md` (checklist).
