# Activation recovery benchmarks

One case is one trained classifier. A prediction counts as correct when it matches the activation used in all four hidden layers. A classifier that gets every image wrong still has a known activation, so we kept weak classifiers in both tests.

## Run the comparisons

From the repository root, follow the [installation instructions](../README.md#run-genome-0), then run the following commands.

```sh
python -m benchmarks.replay
python benchmarks/score.py
python -m unittest -v
```

[`replay`](replay.py) loads the trained Genome-0 checkpoint and runs both batches. It checks all 400 predicted labels against the CSV files, counts correct answers for each part of the model and recomputes the paired intervals below. [`score.py`](score.py) only needs the Python standard library. It counts saved answers for every method and prints the confusion matrices and results for each task.

| Test set | Inputs to Genome-0 | Expected labels and predictions |
|---|---|---|
| CIFAR-10 | [200 × 70 statistics](cifar10.safetensors) | [cifar10.csv](cifar10.csv) |
| CIFAR-100 | [200 × 70 statistics](cifar100.safetensors) | [cifar100.csv](cifar100.csv) |

Each SafeTensors file has one array called `stats`. Row zero corresponds to case 1 in the matching CSV. The [Organic Research charts](https://organicresearch.dev/#benchmarks) use the [same case order and answers](https://organicresearch.dev/assets/results.js). In the CSVs, `truth` is the activation used during training. A blank prediction means the method skipped that case.

The release includes [full tensors for four examples](../examples/cnn3.safetensors) and [their answers](../examples/answers.json). It supports rerunning Genome-0 on all 400 summaries. The other methods use archived predictions. Repeating the image experiments would require the full classifier collection and test images. The answers here are public, so use new classifiers for a blind test.

## Ten new CIFAR-100 tasks

We selected Genome-0 before training these classifiers. We split the 100 fine labels into ten disjoint groups of ten, so each CNN still had ten outputs. For each task we trained five sets of four classifiers. Within each set we held the starting weights, training images, minibatch order and dropout randomness fixed. Only the activation changed.

Each classifier trained for 15 epochs on 5,000 images. The recipes varied the initializer, optimizer, dropout and weight decay across sets. The learning rate was 0.001 and the batch size was 64. We shuffled the 200 checkpoints and predicted each activation independently. The model never saw which four belonged together.

| Method | Before training | After training | Accuracy after training |
|---|---:|---:|---:|
| Genome-0 | 50/200 | 173/200 | 86.5% |
| Earlier prototype | 50/200 | 129/200 | 64.5% |
| Theta-200M readout | 50/200 | 120/200 | 60.0% |

Before training, all four inputs in a set were identical. Any deterministic method that reads one checkpoint at a time had to get exactly one right per set. After training, Genome-0 led both comparisons on all ten tasks.

On 62 classifiers Genome-0 was right and the Theta readout was wrong. The reverse happened nine times. The difference of 53 cases gives a **26.5 percentage point lead** (95% interval +19.5 to +34.0). The lead over the earlier prototype was 22.0 points (+13.5 to +30.5).

We resampled ten whole tasks with replacement 10,000 times, using the same draws for both methods in each comparison. The intervals use the 2.5th and 97.5th percentiles of those differences. This keeps classifiers that share a task together. The intervals describe variation across these ten tasks with one architecture and one partition of the labels.

## The CIFAR-10 comparison

We picked Genome-0 after reviewing the local results on these 200 classifiers. The comparisons below are exploratory. We trained each classifier independently on 8,192 images and kept one checkpoint per run, after 5, 10, 15, 20 or 25 epochs. Each activation appears 50 times. We reserved another 20 classifiers for demonstrations and ten for technical checks.

| Method | First 40 | First 80 | All 200 |
|---|---:|---:|---:|
| Genome-0 | 34 | 69 | 162 |
| GPT-6.3 Astra | 29 | 55 | n/a |
| Theta-200M readout | 28 | 52 | 122 |
| Earlier prototype | 24 | 53 | 136 |
| Claude Opus 5.5 | 22 | n/a | n/a |

The budget covered the first 80 questions for Astra and the first 40 for Opus in the shuffled test order. We fixed those counts before grading. The 40 cases are part of the 80. Every submitted question received a usable answer.

Genome-0 and the hosted models saw the same 70 rounded numbers for each target. Astra and Opus also received ten labeled examples per question, with no tools and up to 8,192 output tokens. The gateway reported the model names. We could not independently verify which backend served each request.

The Theta comparison uses a supervised classifier trained on frozen [Theta-200M](https://huggingface.co/weightspacelabs/theta-200M/tree/f7e7f518f777035b8cb0dedf835603145c3caedf) numerical features. Its encoder saw the full checkpoint with text vectors set to zero. This measures one way of using that encoder. The earlier Organic prototype trained on 19,850 CIFAR-10 snapshots and predicted five training settings. Its [99/100 activation result](https://organicresearch.dev/#settings) came from a different test. The [WeightBench results](https://organicresearch.dev/#weightbench) on the site belong to six other specialists.

### Did the restored classifiers make the same decisions?

We put each predicted function back into its classifier and compared its outputs on 1,000 images with the original decisions, including mistakes. On the 80 shared classifiers, Genome-0's choices matched 95.9% of decisions and Astra's matched 84.0%.

Twenty of those classifiers always predicted the same class. Restricting the comparison to the other 60 gave 94.5% agreement for Genome-0 and 80.3% for Astra. A wrong activation can still preserve an image decision, which explains how agreement can exceed activation accuracy.

## Does the forest help?

| Part of Genome-0 | CIFAR-10 | CIFAR-100 |
|---|---:|---:|
| Neural networks alone | 162/200 | 170/200 |
| Forest alone | 159/200 | 164/200 |
| Equal average | 162/200 | 173/200 |

On CIFAR-100, averaging fixed five neural mistakes and introduced two new ones. The 95% interval for the gain over the neural networks alone ran from -1 to +4 percentage points. Three extra correct answers leave the benefit uncertain.

## Runtime and cost

In the [original measurement](https://organicresearch.dev/#cost), single-classifier inference took a median of 2.36 ms on one Apple M2 Pro CPU thread after loading the model and making five warm-up calls. The checkpoint occupies 16.2 MiB compressed. The arrays occupy 44.4 MiB in memory. Peak process memory reached 340.7 MiB including Python, PyTorch and model loading.

Run `python -m benchmarks.replay --timing` for a local measurement. It cycles through the four examples one at a time, skips five warm-up calls and reports the median of 100 calls. The timer includes computing the summaries and excludes file reads and model loading.

For the first 40 CIFAR-10 cases, the gateway charged $1.96 for Astra and $0.93 for Opus. Genome-0 made no API calls. These charges exclude training and local compute.

## Where the training data came from

We trained Genome-0 on 121,240 labeled snapshots from seven [model zoos by Schürholt and colleagues](https://github.com/ModelZoos/ModelZooDataset). Multiple snapshots can come from the same training run. We converted the parameters into statistics and used the activation labels for supervision.

| Source | Snapshots |
|---|---:|
| [CIFAR-10](https://doi.org/10.5281/zenodo.6620869), large and small | 19,850 + 30,527 |
| [STL-10](https://doi.org/10.5281/zenodo.6631784), large and small | 13,843 + 14,355 |
| [Fashion-MNIST](https://doi.org/10.5281/zenodo.6632105) | 14,585 |
| [MNIST](https://doi.org/10.5281/zenodo.6632087) | 13,982 |
| [USPS](https://doi.org/10.5281/zenodo.6633627) | 14,098 |

The original model zoo collections use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We trained the evaluation classifiers separately on [CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. We found no exact matches to the new cases among 375,522 earlier weight vectors or 130,334 distinct rounded summaries in our check. We cannot rule out prior exposure in other models' training data.

[Model guide](../docs/model.md) · [Back to Genome-0](../README.md)
