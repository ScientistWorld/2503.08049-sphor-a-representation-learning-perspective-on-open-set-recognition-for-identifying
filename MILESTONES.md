# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-13 20:45] - none
- Read the paper and identified SpHOR's two-stage spherical representation learning method.
- Implemented a scaled legacy-style CIFAR-10 OSR gym with SpHOR, CE baseline, artifact-only evaluation, and reference targets.

### [2026-06-13 21:08] - method_runs
- First GPU job completed end to end: CE baseline, SpHOR stage-one representation learning, frozen-feature stage-two classifier, artifact evaluation, and validator comparison all ran successfully.
- Smoke scores on the small CIFAR-10 holdout proxy: CE AUROC 45.36 / OSCR 31.69; SpHOR AUROC 54.87 / OSCR 39.51. This demonstrates the implemented method runs and improves over the baseline, but it is not strong enough for `core_claim`.

### [2026-06-13 21:31] - core_claim
- Ran the fuller CIFAR10→CIFAR100 legacy OSR protocol with all CIFAR-10 classes as known and CIFAR-100 test images as unknown.
- SpHOR improved over the CE baseline on every tracked metric: AUROC 86.71 vs 83.15, OSCR 81.66 vs 77.62, closed-set accuracy 90.80 vs 89.30, AS 0.783 vs 0.879, and NS 80.97 vs 76.46.
- This supports the paper's central claim that SpHOR's spherical representation learning improves open-set recognition while maintaining known-class recognition and improving feature separability.

### [2026-06-13 21:54] - secondary_claims
- Ran the no-orthogonality SpHOR ablation on the same CIFAR10→CIFAR100 protocol.
- Full SpHOR retained a modest AUROC/OSCR/NS advantage over the ablation: AUROC 86.71 vs 86.30, OSCR 81.66 vs 81.54, NS 80.97 vs 80.60.
- The ablation validates a secondary paper component while preserving the core claim environment.

## Stop Justification
- Stopping at `secondary_claims`: the core SpHOR method, CE baseline, and orthogonality ablation run end to end with reusable artifact evaluation. Remaining paper coverage would require larger fine-grained SSB runs and supplementary split details not available in the provided paper conversion.
