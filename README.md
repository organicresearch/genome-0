<h1 align="center">🧬 Genome-0</h1>

<p align="center"><strong>Recover a classifier’s activation function from its weights</strong></p>

<p align="center">
  <a href="https://organicresearch.dev/#genome-0">Organic Research</a> ·
  <a href="#run-genome-0">Quickstart</a> ·
  <a href="docs/model.md">Model Guide</a> ·
  <a href="benchmarks/README.md">Benchmarks &amp; Data</a>
</p>

<p align="center">
  <a href="https://huggingface.co/organicresearch/genome-0"><img src="https://img.shields.io/badge/Hugging%20Face-Genome--0-FFD21E?logo=huggingface&amp;logoColor=FFD21E" alt="Genome-0 on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2E7D32" alt="Apache 2.0 license"></a>
  <a href="#run-genome-0"><img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white" alt="Quickstart with Python 3.12"></a>
</p>

---

You have every weight and bias of an image classifier, but the code that built it is gone. Did the hidden layers use ReLU or GELU? Load the same weights with the wrong activation and the classifier can give different answers on the same images.

Genome-0 predicts that missing function. It reads the weights of a small convolutional network (CNN3) and picks **GELU, ReLU, sigmoid or tanh**. It never runs the classifier or sees an image. On ten new CIFAR-100 tasks, it identified the activation in **173 of 200 classifiers**.

## Reproduce the activation studies

The [research package](studies/README.md) contains the G0-C1 matched-task study and G0-N2 normalization replication, including protocols, checkpoint lineage, per-subject predictions and offline checks. The [rebuild guide](studies/REBUILD.md) covers the original archive inputs, fitting and independent validation.

## Run Genome-0

The [trained model](recovery.safetensors.gz) comes with the repository. These commands use Python 3.12 on macOS or Linux. Once the dependencies are installed, inference runs offline on a CPU.

```sh
git clone https://github.com/organicresearch/genome-0.git
cd genome-0
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python genome.py --input examples/cnn3.safetensors
```

The four predictions should be `relu`, `relu`, `gelu`, `sigmoid`. The first one is wrong. That classifier used GELU, and the [score breakdown](docs/model.md#why-the-first-example-is-wrong) shows how close the vote was. We took the first four classifiers from the [CIFAR-100 test order](benchmarks/cifar100.csv).

## What the weights gave away

We trained four copies of a classifier with identical starting weights. Each saw the same images in the same order. Only the activation function differed. Each copy used its assigned function in all four hidden layers.

Before training, Genome-0 had to give all four copies the same answer. After training, it could usually tell them apart. Across 50 sets like this, its accuracy rose from 25% before training to 86.5% afterward. A classifier we trained on frozen Theta-200M features got 120 right.

![Correct predictions out of 50 per activation. CIFAR-10 and CIFAR-100 respectively: GELU 22 and 37, ReLU 40 and 41, sigmoid 50 and 49, tanh 50 and 46.](docs/activations.svg)

Each square is one classifier. On CIFAR-10, Genome-0 recognized every sigmoid and tanh network. GELU was harder. Of the 50 GELU networks, it labeled 22 correctly and mistook another 22 for ReLU.

## Benchmarks

Run `python -m benchmarks.replay` to check all 400 Genome-0 predictions against the saved answers. To count the results for every method without installing dependencies, run `python3 benchmarks/score.py`.

| Classifiers | Genome-0 | Earlier prototype | Theta-200M readout | GPT-6.3 Astra | Claude Opus 5.5 |
|---|---:|---:|---:|---:|---:|
| CIFAR-100, ten tasks | **173/200** | 129/200 | 120/200 | n/a | n/a |
| CIFAR-10, full set | **162/200** | 136/200 | 122/200 | n/a | n/a |
| CIFAR-10, first 80 | 69/80 | 53/80 | 52/80 | 55/80 | n/a |
| CIFAR-10, first 40 | 34/40 | 24/40 | 28/40 | 29/40 | 22/40 |

We chose Genome-0 after seeing the local CIFAR-10 results. Those comparisons are exploratory. Astra saw the first 80 classifiers and Opus saw the first 40. The table uses `n/a` when a method covered only part of a set or skipped it entirely. We fixed our model choice before training the CIFAR-100 classifiers. [How we ran the comparisons](benchmarks/README.md)

## What gets lost in 70 numbers

Genome-0 summarizes the weights and biases of five layers separately. Seven statistics per tensor reduce 10,853 numbers to 70. Three neural networks share half the final vote. A forest of 96 trees gets the other half.

We tested what that leaves out by shifting the first layer's output channels by one position without changing the next layer. The next layer still expected the channels in their original order.

All 70 statistics stayed the same. The classifiers changed **84,410 of 200,000 image decisions**. Genome-0 had no way to spot the difference.

The [model guide](docs/model.md) explains how to export your own CNN3 and where these predictions break down. The [research update](https://organicresearch.dev/#benchmarks) lets you inspect the 40 shared cases one at a time.
