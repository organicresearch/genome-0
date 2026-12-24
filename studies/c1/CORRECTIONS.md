# Changes and clarifications

## Before joining any evaluation predictions to truth

The protocol names the released model and its own 96-tree score component unambiguously. That primary comparison, its 48 tasks, estimand, cutoff and analysis remain fixed. Its background sentence mistakenly assigned 163 of 200 historical CIFAR-100 successes to the embedded forest. The earlier paper reports **164** for that component and **163** for an independently fitted CPU ExtraTrees classifier with the same hyperparameters. The historical difference against the embedded forest was 4.5 points. The five-point difference and reported pilot dispersion referred to the CPU fit.

A test intended to verify the new CPU fit against the original embedded trees exposed the error. The original and newly fitted forests differ on 48 of 1,400 unlabeled development, primary and repeat argmaxes. The older reconstruction already documented that the fitted trees were not bitwise identical to the released artifact. We compare the CPU fit with the earlier CPU reconstruction and separately report the contrast with the frozen reader using both forest artifacts. No alternative is substituted for the designated primary. The earlier failed assertion and diagnostic outputs are retained. This correction was made before evaluating the primary or secondary test accuracy.

A staging worker missed its imported booking helper and an archive worker omitted a parent directory. Both stopped before training or scoring and were corrected. All Modal attempts are counted. Two slow local archive checks timed out before completion. The complete canonical image archives were verified in Modal. Partial files are not study inputs.
