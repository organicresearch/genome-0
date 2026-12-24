# Rebuilding from source

Use the [audit](README.md) first. The following steps are for a new reproduction. They involve large public downloads, model training and time on a GPU. No step provisions compute. Use hardware you have permission to use, review [terms and attribution](SOURCES.md) and keep downloaded files and regenerated tensors private. The original jobs used x86-64 Linux CPU and CUDA workers and separate CPU analysis. Hardware, libraries, JPEG decoding and floating-point order can change byte-level results.

## 1. Prepare a disposable tree

Run in a shell with `set -e`. Start in `studies/` in a complete checkout. Use Python 3.12, a recent curl and a little-endian host. The full replay in the README uses NumPy 2.5.5, PyTorch 2.10.0, SciPy 1.18.1, scikit-learn 1.8.0 and Pillow 12.2.0. The paths below use a directory outside the checkout. Allow at least 55 GB just for the source-archive stage and extra storage for image banks, intermediate tensors and isolated environments. Keep the original checkout read-only.

```sh
set -e
export CODE="$PWD"
export BASE="$(mktemp -d)"
export WORK="$BASE/work" G0_CACHE="$BASE/images"
python3.12 -m venv "$BASE/cpu"
. "$BASE/cpu/bin/activate"
python -m pip install -r "$CODE/c1/requirements.txt"
python -B "$CODE/prepare.py" "$WORK"
export A="$WORK/reconstruction"
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
```

`prepare.py` copies the selected code, identifiers, prior release and predictions. It creates scratch space for the reconstructed weights and scoring files. The checks below bind regenerated inputs to the archived evidence. Never run with Python optimization enabled.

## 2. Reconstruct the training set and fit the reference design

The seven archives have fixed sizes and two digests each. Acquire them on a host with network access. Afterward work offline in an isolated environment without credentials. The rebuild reads checked archive members on CPU with restricted loading. Preserve the validation checks.

```sh
cd "$A"
for zoo in cifar-large cifar-small usps mnist stl-small stl-large fashion
do
    python pipeline/download.py "$zoo" archives
done
for zoo in cifar-large cifar-small usps mnist stl-small stl-large fashion
do
    name="$zoo"
    if [ "$zoo" = cifar-large ]; then name=rand; fi
    python pipeline/rebuild.py "$zoo" "archives/$name.zip" "receipts/$zoo.npz"
done
python pipeline/assemble.py
python pipeline/refit.py fit
python pipeline/refit.py score recovery.safetensors.gz
python pipeline/check.py
cd "$WORK/c1"
python lineage.py
```

Check `reconstructed/counts.json`, the ordered assignment digests and `expected/`. The training horizon is epochs 0 through 25 even where longer runs exist. Related snapshots must stay together. Compare `locks/lineage.json` to the original before using the resulting row order. The CPU refit produces a new model. The frozen scores always use the original compressed reader. The public CIFAR panels used here are historical reproduction checks.

## 3. Rebuild image banks and subjects

Keep the active environment and the absolute paths above. The following section retrieves the Tiny ImageNet and CIFAR-100 archives and the recorded Quick, Draw! shards. Recreate the sampling plan before training. The scripts check decoded bank identity. The 296,960 selected image rows also serve as the collision reference for G0-N2.

```sh
cd "$WORK/c1"
mkdir -p "$G0_CACHE"
curl --fail --location --output "$G0_CACHE/tiny.zip" https://cs231n.stanford.edu/tiny-imagenet-200.zip
curl --fail --location --output "$G0_CACHE/cifar100" https://cave.cs.toronto.edu/kriz/cifar-100-binary.tar.gz
W="$G0_CACHE" python quick.py
python regenerate.py plan
python regenerate.py banks "$G0_CACHE"
```

Use a dedicated x86-64 Linux CUDA machine for the full training. Install `uv` and use the frozen lock in `c1/`. The source directories and bank cache must be available at the specified paths on that machine. Use a new cache for each attempt. The comparison files record any discrepancy.

```sh
uv run --frozen python regenerate.py subjects "$G0_CACHE" --panels all
python "$CODE/prepare.py" "$WORK" --import-records "$G0_CACHE"
python custody.py
python verify_model.py
python regenerate.py smoke "$G0_CACHE"
```

The strict import verifies 27 subject files, 11 behavior files and 8 transformer files before copying any. It refuses a mixed historical and regenerated dataset. If a new platform diverges, preserve its comparison file and report the divergence as an independent run. Do not replace archived hashes. For the narrower subject generation test, choose `--panels core` in a fresh cache instead of `all`. The smaller run omits panels needed by the import step.

## 4. Analyses and refits

Run in the scratch copy. Keep `A` set. The stored case predictions provide independent targets for comparison. The primary analysis and component controls are separate from the later kernels and adapters.

```sh
cd "$WORK/c1"
python primary.py
python comparisons.py core 19850 121240
python trajectories.py
python diagnostics.py
python followup.py
python behavior.py
python policy_metrics.py
python vit_metrics.py
python vit_roles.py
python refit_control.py "$WORK/refits" --all --reconstruction "$A"
python representation_inputs.py extract "$WORK/flat"
python "$CODE/verify_inputs.py" "$WORK/c1"
mv stats/kernels "$WORK/archived-kernels"
python kernels.py
```

For a lighter reader refit use `--readers` in place of `--all`. The exact SVM calculation can be slow. Compare recorded seed-level accuracies, assignments and class recalls. A new fit can give a slightly different score without changing the frozen model. The input statistics, feature construction, fit routines and bootstrap are defined in `genome.py`, `learn.py`, `classical.py`, `comparisons.py` and `methods.py`.

The 80- and 160-input kernel controls require the feature files produced just above. The command `representation_inputs.py extract` reopens the pinned archives and verifies each selected tensor digest before producing temporary flattened weights and path statistics. The optional Theta adapter requires the separate environment in `c1/theta/`. Acquire exactly `config.json`, `model/config.json`, `preprocessing/lape_config.json` and `model/model.safetensors` from the [pinned model](https://huggingface.co/weightspacelabs/theta-200M/tree/f7e7f518f777035b8cb0dedf835603145c3caedf). Place these files under `$WORK/model/f7e7f518f777035b8cb0dedf835603145c3caedf/` preserving those names. The loader checks the complete set, sizes and hashes. This stage can require substantial RAM, disk and GPU memory.

```sh
cd "$WORK/c1"
uv run --project theta --frozen python representation_inputs.py theta "$WORK/flat" --theta-root "$WORK/model"
python "$CODE/verify_inputs.py" "$WORK/c1" --theta
python refit_heads.py check "$WORK/ridge" --ridge --archive "$A/archives/rand.zip"
uv run --frozen python refit_heads.py train "$WORK/heads" --archive "$A/archives/rand.zip"
```

## 5. Replicate the prospective normalization panel

Read [PLAN.md](n2/PLAN.md) and [Registration.md](n2/Registration.md) first. Use the original G0-N reference subjects from step 3. The order below prevents exposure to the new evaluation outcomes during fitting. The initial hashes in `n2/C1.sha256` are relative to `$WORK/c1` after the subject import. A regenerated record carries its own timestamp.

```sh
cd "$WORK/n2"
python -m pip install pyarrow==22.0.0
export N2="$BASE/n2-cache" REF="$BASE/reference" FITS="$BASE/fits" SCORES="$BASE/fresh"
python sources.py "$N2" prior hasy 0 1 2 3 4 5 6 7 choose --previous "$G0_CACHE/media" --study "$WORK/c1"
cmp tasks.json "$N2/tasks.json"
python probes.py "$REF" --extract "$WORK/c1"
python -c 'import json,sys; a,b=[json.load(open(f)) for f in sys.argv[1:]]; assert a["frozen"]==b["frozen"]' probe-lock.json "$REF/probe-lock.json"
```

Use an x86-64 Linux host with the pinned CUDA environment for training. The original used a single NVIDIA H100, PyTorch 2.10.0 with CUDA 12.8 and cuDNN 91002. See `audit.json` and `blocks.csv`. Use a compatible x86-64 CPU backend for the initialization check. An arm64 CPU reproduced only 50 of 100 initialization hashes in a portability test. All 100 matched on the original architecture. Leave every subject in its assigned group, including constant classifiers.

```sh
cd "$WORK/n2"
uv run --project "$WORK/c1" --frozen python study.py "$N2" "$FITS" --device cuda --batch 50
python blind.py collect "$FITS" "$REF" "$SCORES"
python blind.py predict "$SCORES/features.npz" "$REF" "$WORK/c1/recovery.safetensors.gz" "$SCORES"
```

Record the new `signed.json` before opening the scoring key. In a blinded procedure supply only the anonymous features, fitted reference material and frozen reader to the prediction step. Then run the analysis. To plot a new result, put a copy of `figure.py` alongside the new `outcomes/` directory.

```sh
python analyze.py "$SCORES" "$SCORES/outcomes"
cp figure.py "$SCORES/figure.py"
python "$SCORES/figure.py" > "$SCORES/paired.tex"
```

Compare all four arms, both sources, recalls, validation results, constant predictions and intervals. The primary contrast is identity minus full layer normalization in frozen-reader accuracy. The bootstrap resamples ten tasks per source with replacement, together across arms. The effect size and the validation comparison can differ independently.

## What was tested for this release

In fresh environments we reran the NumPy audit, model tests, locked forecasts, all main comparisons and display generation. A separate reconstruction test used retained verified arrays to exercise the strict importer, lineage rebuild, frozen inference on 1,400 subjects, image checks, a CPU quartet, training trajectories, intervention and transformer analyses. Refitting the 20 normalization diagnostics reproduced all 16,000 historical decisions and the G0-N2 score file byte for byte. The new G0-N2 subjects were trained in full. The seven-archive recovery and earlier GPU subject generation were separate study operations. A new full download and end-to-end training of every original subject and adapter was outside the release test.
