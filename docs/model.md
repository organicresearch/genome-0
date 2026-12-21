# How Genome-0 reads a checkpoint

A PyTorch convolution has a weight tensor and usually a bias tensor. ReLU has neither. If you keep just the parameters of a CNN, nothing in the file has to say whether the author put ReLU or GELU after a pooling layer.

The choice still affects training. ReLU sets negative inputs to zero. GELU lets some negative values through. The two functions also pass different gradients back to the convolution. Over many updates, two copies of the same filter can end up with different distributions of weights. Genome-0 learns to recognize those patterns across layers.

## The classifier it expects

The [CNN3 layout](https://github.com/HSG-AIML/NeurIPS_2022-Generative_Hyper_Representations/blob/cdac0bfb1885e00799dcce80b8abeccd1dca02d7/src/ghrp/model_definitions/def_net.py#L317-L384) takes a 32 × 32 RGB image. Each unpadded convolution feeds a 2 × 2 max pool, then the activation. After the third pool, the 15 channels each have four values. The network flattens those 60 values and applies the same activation again after the first dense layer. The last layer outputs ten logits.

| Layer | Weight shape | Bias shape | Parameters |
|---|---|---|---:|
| Conv 1 | 16 × 3 × 3 × 3 | 16 | 448 |
| Conv 2 | 32 × 16 × 3 × 3 | 32 | 4,640 |
| Conv 3 | 15 × 32 × 3 × 3 | 15 | 4,335 |
| Dense 1 | 20 × 60 | 20 | 1,220 |
| Output | 10 × 20 | 10 | 210 |

Genome-0 makes one choice for all four hidden layers. A model that mixes activations, uses a different function, or happens to have the same parameter count can still get an answer. Check the architecture before trusting the label. In a separate test on fully connected networks, Genome-0 recovered only 398 of 1,024 activations.

## Export a classifier

With a trained PyTorch model in memory, put its five layers in forward order. Adjust the attribute names to match your model.

```python
from safetensors.numpy import save_file

layers = [model.conv1, model.conv2, model.conv3, model.fc1, model.fc2]
tensors = [t for layer in layers for t in (layer.weight, layer.bias)]
arrays = {
    str(i): t.detach().cpu().float().contiguous().numpy()[None]
    for i, t in enumerate(tensors)
}
save_file(arrays, "my-cnn.safetensors")
```

Run `python genome.py --input my-cnn.safetensors`. Add `--output predictions.json` to save the report. Choose a new filename each time.

The CLI accepts a SafeTensors file of at most 128 MiB. Use finite floating point values and keep a batch dimension even for one classifier. Each file can hold 1 to 4,096 classifiers in any one of these formats.

| Keys | Shape | Order |
|---|---|---|
| `0` through `9` | Each shape above prefixed by N | Weight then bias for each layer |
| `flat` | N × 10,853 | Same sequence, flatten each tensor in row-major order |
| `stats` | N × 70 | Seven numbers per tensor in the same sequence |

## What the model computes

For each tensor, [`seven`](../genome.py) computes the mean, population variance, minimum, 25th percentile, median, 75th percentile and maximum, in that order. Quantiles use linear interpolation. Genome-0 rounds these values to four significant figures. For example, the first 432 weights of the first bundled CNN become this row.

```text
mean       variance   min      Q1       median   Q3       max
0.008254   0.06936   -0.5139  -0.2112   0.0144   0.2333   0.4912
```

The next seven numbers summarize its 16 biases. Keeping them separate matters. A bias can move a long way from its initial value of 0.01 even when the mean of the much larger weight tensor barely changes.

The `design` function expands the 70 numbers to 236 features. These include distances from the initial bias, the spread of each tensor and differences in scale between consecutive layers. Every extra feature comes from the original summaries.

Two kinds of classifiers use those features.

* Three neural networks each have hidden layers of 256 and 128 units with layer normalization and GELU. They use a saved median and median absolute deviation, an inverse hyperbolic sine transform and standardization. Each network returns four softmax scores. We average the three vectors. Together the networks have 284,556 learned parameters.
* A forest of 96 extremely randomized trees uses the 236 features directly. Each tree returns the class frequencies at the leaf it reaches. We average those vectors across trees.

Genome-0 averages the two results and returns the highest scoring label. The compressed [checkpoint](../recovery.safetensors.gz) stores the neural parameters, normalization constants and tree arrays. The loader verifies its SHA-256 digest before decompression.

## Why the first example is wrong

The first CNN in [the example file](../examples/cnn3.safetensors) used GELU. The neural networks favored ReLU. The forest's top choice was tanh, but its score for GELU was close. Neither chose the correct answer on its own.

| Source | GELU | ReLU | Sigmoid | Tanh |
|---|---:|---:|---:|---:|
| Neural mean | 0.383 | 0.514 | 0.081 | 0.022 |
| Forest mean | 0.267 | 0.243 | 0.165 | 0.325 |
| Final score | 0.325 | **0.378** | 0.123 | 0.173 |

The margin is the gap between the top two scores, about 0.053. Scores sum to one, but they are uncalibrated. A top score of 0.8 does not imply an 80% chance of being right. The field `selected_at_0_8` records whether the top score reached that cutoff. On CIFAR-100 it selected 87 classifiers, of which 85 were correct. Only 23 of the 100 GELU and ReLU classifiers made that cut.

To inspect the two votes separately, run this Python snippet from the repository root.

```python
import genome
from safetensors.numpy import load_file

batch = load_file("examples/cnn3.safetensors")
reader = genome.load_reader()
x = genome.read_records(batch)
for name, scores in genome.predict(x, reader).items():
    print(name, {k: round(float(v), 3) for k, v in zip(genome.CLASSES, scores[0])})
```

For repeated calls, load the reader once and use `genome.describe(genome.infer(batch, reader=reader))` to get the same fields as the CLI.

## When equivalent weights give different answers

Multiply a ReLU channel's filter and bias by four and divide its outgoing weights by four. The two factors cancel because ReLU scales proportionally for positive multipliers. The individual tensors now have different statistics.

We applied alternating factors of 4 and 0.25 to the first layer of 50 ReLU classifiers. All 50,000 image decisions stayed the same. Genome-0 changed 17 activation predictions.

The experimental `--balanced` option adjusts incoming and outgoing scales before computing summaries. It eliminated all 17 flips in this test. Across the entire CIFAR-100 set it got 175 right instead of 173. The 95% interval for the difference ran from -1 to +3 percentage points. We use ordinary inference for the benchmark. Balancing requires the actual tensors, and the same rescaling can change how other activation functions behave.

[Benchmark design and training sources](../benchmarks/README.md) · [Back to Genome-0](../README.md)
