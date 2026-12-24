# G0-N2 | Fresh normalization study

This is a prospective internal analysis plan, fixed after the six-cell exploratory study G0-N. It is not an externally registered protocol. Public data acquisition, label-count inspection, private source processing and a synthetic device speed check began before this lock. No G0-N2 subjects have been trained or scored. The test is about a change in recovery under one training policy. It does not reopen the G0-C1 reader competition or replace any of its subjects.

## Sample and assignment

Use two collections absent from G0-C1 and G0-N and from the archived reader training sources. Use the Food-101 training rows from ethz/food101 at 83488de741c1bd1ce27aa6a2b33e19c7bdf92ca9 (eight train shards in file order, row as stored) and HASYv2, record 259444 (labelled PNG paths in lexical order). See food.json and sources.py. Do not release the raw image banks or any writer identifiers. Convert photos to RGB, resize to 32 by 32 with a box filter, and repeat the 32 by 32 grayscale math symbols over three channels. Discard any exact RGB pixel match to any of the original 296,960 G0-C1 images. Then retain only the first instance of each identical decoded RGB array, processing food first. Search for exact copies only. Eligibility requires at least 424 remaining images. Stop and amend the sample plan before fitting subjects if either collection has fewer than 100 eligible labels.

Independently permute the sorted eligible category identifiers with NumPy default_rng and design.seed("N2","partition",source). Use the first 100 in ten consecutive disjoint groups of ten. Within each class sort by shard and row or numeric file ID, permute with seed("N2","shuffle",source,category), take 384 training images then 40 for validation. No balancing by observed performance, augmentation, test-time fitting or early stopping. The split is by images within categories, with no requirement of disjoint photographers or writers. No claim of author-independent handwriting recognition. Standardize channels using training pixels only, within task.

Each of 20 groups has five unique starts. Work in the order food00 through food09, then hasy00 through hasy09. Call each start <task>-s00 to <task>-s04. Draw the initialization recipes from four successive permutations of the original 32-entry GRID with seed("N2","grid"), retaining the first 100 entries. Only its initialization field is active. Use seed("N2",kind,start) for weights, bias and schedule with kind "weights", "bias" and "schedule". Each initial network uses all four activations in turn (GELU, ReLU, sigmoid, tanh), each shared across the same four sites. Cross each with identity, centering alone, root-mean-square division alone or full non-affine layer normalization. Thus the 100 matched blocks contain 1,600 subjects and 400 per arm. Match weight values and bias 0.01, images, labels, activation order and all 30 epochs of minibatch order by start. Compare fingerprints for initial tensors and sample orders. Only the hidden transformation and activation differ across a block.

## Training and scoring

Use unmodified G0-N extended.train with norm=True and transform in (plain, center, rms, full), CNN3, constant bias, 30 epochs. AdamW (0.003 to 0.0001 by cosine, decay 0.001), batch 64, gradient norm cap 10, no dropout. Transform each example over all hidden coordinates after pooling where applicable and immediately before activation, epsilon 1e-5 inside each square root. One hardware backend for all arms. Prefer the prior CUDA stack if authorized and available, otherwise local PyTorch Metal or CPU. Use common batch partitions across arms. Hardware changes can alter training numerics. Retry interrupted jobs with the same assignment. Log failures. A nonfinite fit triggers a documented investigation, never a silent omission. Keep all subjects including chance-level and constant networks.

Fix the original Genome-0 weights (compressed SHA-256 8cef6bd898581b6036d77f6ecbf17d3ffb8999a1b3b018e040026e3d8cfa58d6). Rank by the released equal-weight pool without any recalibration. Only the same ordered, four-significant-figure 70 tensor statistics enter the reader. Replay epoch zero as a matched-start control. Refit separate 96-tree diagnostics using genome.design and learn.extra, one per original policy and seed (4027, 8191, 13007, 20011, 30011), on the same 15 reference tasks, 300 epoch-30 examples per arm from G0-N. Reproduce original diagnostic predictions before testing. No new images, new subjects, task or sample IDs, schedules, validation outcomes or truth labels enter fitting. Predict all four test arms from each of these four fit populations and report mean individual-fit accuracy, never majority voting. No ablation, reader or seed selection. Keep signing and scoring separate. Save prediction digests before joining them to G0-N2 outcomes.

## Endpoints

The sole primary estimand is the frozen reader's identity accuracy minus its full layer normalization accuracy in percentage points, averaged equally over 20 task means. Within a task average 20 paired case differences. Compute a two-sided 95% percentile interval from 50,000 paired whole-task resamples, sampling ten tasks with replacement from each source independently and maintaining source weights. Generate one index matrix in lexical source and task order using NumPy default_rng(61603), as in methods.resampling. Use linear quantiles. Positive lower endpoint supports a replicated decline on this panel. An interval spanning zero is inconclusive. A wholly negative interval contradicts the earlier direction. Report every outcome. This tests the direction, not equality with the earlier magnitude.

Other estimates are descriptive. Report recovery, per-activation recall, mean subject validation accuracy over 400 images, constant counts, both sources and all arms, and per-fit variation. Report paired intervals for the two partial transformations versus identity, the validation difference, and the matched-policy diagnostic advantage over the frozen reader and over a plain-trained diagnostic. No claims of simultaneous coverage. All intervals condition on the sampled sources, recipes and fitted readers. Do not treat repeated snapshots, reader fits or individual networks as independent tasks. Release derived, de-identified tables, source identifiers, code and hashes subject to distribution permissions.

## Before training

The plan was fixed before completing the input audit. No amendment was needed. We found 101 eligible Food-101 categories and 110 eligible HASYv2 categories. There were no exact decoded matches to the G0-C1 bank. Twenty diagnostic fits matched all 16,000 earlier decisions across the four selected conditions. These SHA-256 values bind the analysis files, data selection and model record before the new subjects are trained.

```text
0c62593af2d9493e25d8089e66e6d143c7785ae0671b4ee61cf5cf45d6900b78  C1.sha256
afe16a16123fc91320b39cdfa8ec0e84310f44bef027678bad65183fa8143f08  PLAN.md
c5fe41102e2814988a4dbd1c4314420914e1eff6b6e2df441ee9e3d0f09882a2  acquire.py
e2795235cd25ca018ccffaddb9a03f0cab0ca3a478a3f2c99c1e7ee2e2d55a3c  analyze.py
f9f309684197b2d34dde0f7723745a8143b4da5327b45894496f7d6d3e3eb3d8  blind.py
4ce0783810eed08fa818028e16fb3e94bb96e4be07c56992e1c73dba082510e9  design.py
adefa0b0900c1122405d6bcb77905bf1f0de244a8a75b048dba92fed89613114  extended.py
774d934b0427fc06f9063ee7a3ada20376a87e79eaf70249989988412c9c5cca  food.json
a5f095fab209b2d591588cb4b90e34af8e8b9b9b6973ee903a044e03352aba67  genome.py
ea3b3789de711dafdca29bc103fb9a38e2b97bf3e84101f2fbf43af23b67ddb5  probes.py
b23a17fb25741a9bffb5f3e4574b33a404d8d6cab28dafa15ca78ead1c27df1e  sources.py
142b35a3ac41b6893dd9b1cb41cb3c25d01842824a3d8dad9b8d1b1d93554dfc  study.py
01e072d05154461ab6a975dd33d16d7f7f0e42ad87e1e8c538859976b1c3edeb  probe-lock.json
6bcbfebf42e8f192829d537149948402c47bc4185407a88154be208482b5bb27  tasks.json
9203823be086a0105e3877e44ac30a1292020ea923f6895a535aebd732a1624e  decoded bank in C order
65559d1e6e9a637c09552c6f70b266b2f4d6176843e083a4692739148fc4d499  selected membership per sources.py
```
