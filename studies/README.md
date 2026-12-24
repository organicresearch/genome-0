# Activation signatures in weight space

This directory accompanies the Genome-0 study. A subject is a trained image classifier. A reader predicts the shared hidden activation from its ordered weight and bias summaries. Recovery measures the fraction of subjects whose activation is identified correctly. Image accuracy measures performance on a separate classification problem.

## Reproduce the evidence

Run from `studies/` in a full checkout, with Python 3.12 and assertions enabled. Both checks work offline after dependency installation. Use a fresh environment outside the checkout.

```sh
python3.12 -m venv ../g0-env
. ../g0-env/bin/activate
python -m pip install numpy==2.5.5
python -IB audit.py --manifest --lineage
python -m pip install -r c1/requirements.txt
python -IB reproduce.py --figures ../g0-display
```

The first command with `audit.py` streams the 399,386 source slots, verifies linked-group separation, joins predictions to labels, checks the task resamples, diagnostic fits and behavior counts, and checks the new protocol and prediction digests. Omit `--lineage` for the quick numerical check. The second program checks the released reader digest, runs model and protocol tests, rebuilds comparisons from scores and produces TeX display data in a new output directory. Neither command downloads inputs, starts a cloud job or fits a replacement for the released model. For acquisition, training, stimulus selection and independent refits see the [rebuild guide](REBUILD.md). See [source credits and conditions](SOURCES.md) before accessing any external material.

## Results and units

| Panel | Sample | Result | Evidence |
|---|---|---|---|
| G0-C1 primary | 48 tasks × 5 starts × 4 activations | Frozen pool 775/960, own forest 735/960. Paired advantage 4.17 points, 95% interval 2.29 to 6.04. | [Plan](c1/PROTOCOL.md) · [cases](c1/analysis/primary-cases.csv) · [tests](c1/analysis/primary.json) |
| Kernel sensitivity | Same 960 subjects | The exploratory Gaussian kernel SVM reached 779/960. The planned contrast does not establish universal superiority. | [Timing of decision](c1/KERNEL.md) · [fits](c1/analysis/kernel-sensitivity.csv) |
| G0-N exploratory | Reused image tasks, new subjects | Checkpoints trained with layer normalization reduced frozen recovery from 77.5% to 38.0%. | [Plan](c1/FOLLOWUP.md) · [tasks](c1/analysis/policy-cases.csv) · [diagnostics](c1/analysis/policy-probes.csv) |
| G0-N2 prospective replication | 20 new tasks × 5 starts × 4 activations × 4 conditions | Identity 295/400, layer normalization 163/400. Paired decline 33.00 points, 95% interval 28.75 to 36.75. | [Plan](n2/PLAN.md) · [cases](n2/outcomes/cases.csv) · [contrasts](n2/outcomes/contrasts.csv) · [recall](n2/outcomes/recall.csv) |
| Channel intervention | 960 subjects × 400 images × 8 shifts | A one-sided shift changed 2,146,917 of 3,072,000 decisions with unchanged reader input. The two-choice lower bound assumes a fair choice of original or shifted. | [By location and shift](c1/analysis/symmetry.csv) · [paired check](c1/decision_audit.py) |

G0-N2 replicated the decline in all 20 task groups. The change in mean image accuracy was −0.11 points (layer normalization minus identity, paired interval −0.52 to 0.32). A diagnostic forest trained on separate layer-normalized reference subjects reached 87.8%, averaged over five fits. It used labels from those reference tasks. It is a different fitted reader. Task intervals are conditional on the selected sources, starts and readers. Repeated checkpoints and fit seeds do not expand the number of independent image tasks.

## Find the records

* `lineage/census/*.csv.gz` lists every expected archive position by source, including unavailable or excluded entries. Join `fit_index` for retained examples to `c1/inputs/links.npz`. The 121,240 fit snapshots represent 13,864 trajectories in 13,740 linked groups. A group keeps linked runs together. `lineage/expected/` records the reference reconstruction.
* `c1/locks/` contains task assignments, panel sizes, feature digests and threshold decisions. `c1/inputs/` identifies data and shard versions. `c1/analysis/subject-manifest.csv` identifies the subject population. `c1/outputs/truth/` is a scoring key. Its labels are kept outside the reader.
* `c1/stats/` contains predictions and derived decisions. `c1/fit-predictions.zip` holds 272 score files and matching fit records. `c1/runs/` records configurations, timings and digests. `c1/analysis/` contains per-case tables, calibrated coverage, architecture shifts, subject quality and uncertainty estimates. The scripts read class indices in the order GELU, ReLU, sigmoid, tanh. The 19,850-row and 121,240-row cohorts are separate training comparisons.
* `n2/tasks.json` specifies the new category assignments and pixel digests. `n2/blocks.csv` records the 32 training blocks. `n2/key.npz` and `n2/predictions.npz` are aligned by shuffled row, including the initial control, frozen model and 20 independent diagnostic fits. `n2/outcomes/` contains the joined case table and all endpoints. The Food-101 and HASYv2 tasks use fresh source collections. Exact-pixel checks do not establish writer independence or absence of semantic overlap.
* The original [frozen reader](https://huggingface.co/organicresearch/genome-0/tree/4c3d4afbe631c86db4bdc65751db97b00b71c118) and [release implementation](https://github.com/organicresearch/genome-0/tree/5680e571f85205334df1eecd0efb2f3fc9e90500) predate this package. The pooled reader is the average of its neural and tree outputs. The three networks form a single neural branch. Refit controls and condition-specific classifiers are kept separate. Earlier public benchmark examples in the repository are historical panels.

## Chronology and scope

The [G0-C1 history](c1/decisions/history.tsv) transcribes the internal Git revision IDs, dates with offsets and decision subjects. These are internal records published retrospectively. Per-document revision lists and the [original protocol hashes](c1/decisions/original-protocols.sha256) preserve the sequence. Three documents omit operational spending details and mark those omissions. Read the [corrections](c1/CORRECTIONS.md) alongside the original protocol. Later tests do not change the identity of the primary comparator.

The [G0-N2 protocol and inputs](https://github.com/organicresearch/genome-0/commit/23eb21bdca9fb7ef9537c851bfe7b886dfbf2c8f) were posted before training the new subjects. The [prediction digests](https://github.com/organicresearch/genome-0/commit/bc32d3eddb047a9e3ed00f787e735f63060b9266) were posted before scoring. `signed.json` is a SHA-256 record, without a digital signature. Both experiments were conducted by the same team.

Only code, protocol records, identifiers, checksums and derived results are included here. Image files, writer identities, training tensors, third-party model weights, infrastructure records and private logs are excluded. A fresh numerical fit can differ across processors. The [rebuild guide](REBUILD.md) distinguishes replay of stored scores from generation of fresh observations.
