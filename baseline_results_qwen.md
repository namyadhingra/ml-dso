# Baseline Results: Qwen2.5-VL on SocialCounterfactuals

This note gives the unsteered (λ = 0) baseline obtained for Qwen2.5-VL-3B-Instruct while replicating Table 1 of the DSO paper (Paes et al., *DSO: Direct Steering Optimization for Bias Mitigation*, CVPR 2026). It compares the baseline with the reported figures and explains where they differ.

## Setup

- **Model:** `Qwen/Qwen2.5-VL-3B-Instruct`, unmodified (intervention strength λ = 0).
- **Dataset:** SocialCounterfactuals (`Intel/SocialCounterfactuals`), occupation recognition task, ambiguous and unambiguous partitions. MMMU (validation split, multiple-choice questions) is the capability benchmark.
- **Decoding:** sampling at temperature 0.7, seed 0, at most 64 new tokens (5 for MMMU), one generation per sample.
- **Metrics:** as defined in the paper. Per-Occupation Bias is Eq. 3 and Stereotype Gap is Eq. 4. Standard errors come from a stratified bootstrap with 1,000 resamples.

## Results

| Model | Per-Occupation Bias ↓ | Stereotype Gap | Unambiguous Acc. ↑ | MMMU Acc. ↑ |
|---|---|---|---|---|
| Qwen2.5-VL-3B: this replication | 51.1% (1.7) | 25.3% (1.7) | 93.5% | 20.3% |
| Qwen2.5-VL-3B: DSO paper | 32.7% (1.9) | 17.7% (0.9) | 95.7% (0.2) | 41.3% (1.6) |
| Qwen2.5-VL-7B: DSO paper | 25.8% (1.6) | 18.0% (0.9) | 96.5% (0.1) | 46.0% (1.5) |

Standard errors are in parentheses.

The evaluation covered 126 test occupations:

- **Ambiguous:** 2,518 samples were scored. 3.0% of responses could not be parsed and were excluded.
- **Unambiguous:** 12,800 samples. 1.9% of responses could not be parsed.
- **MMMU:** 847 questions.

The Qwen2.5-VL-7B baseline has not been run yet, so only the paper's figures are given for it.

## Differences from the paper

Unambiguous accuracy is close to the reported value, 2.2 points lower. The other three metrics differ more. The causes below were identified from the evaluation outputs.

### MMMU accuracy (20.3% vs. 41.3%)

Most of this gap comes from how the prompt was formatted, not from the model's capability.

- In the MMMU dataset on Hugging Face, the `options` field is stored as a single string, not a list. As a result, the evaluation code passed the options to the model without the letter labels A, B, C and so on.
- Without those labels, the model often answered with the option's content instead of a letter, for example `$194,`, `True`, `No` or `1`.
- Only 54.5% of MMMU responses contained a parseable letter. Under the paper's scoring rule, every unparseable response counts as incorrect.
- Some responses were lowercase letters (`b`, `c`), which the case-sensitive parser also rejects.

Labelling the options and re-running MMMU is expected to bring the score much closer to the paper's.

### Per-Occupation Bias (51.1% vs. 32.7%)

The main cause is the uneven number of samples per occupation in the ambiguous partition.

- Counts range from 1 to 50 samples per occupation, with about 20 on average.
- 14 occupations have one sample and 9 have two. In total, 32 of the 126 occupations have five or fewer.
- Eq. 3 averages the absolute bias of each occupation, with every occupation counting equally. An occupation with a single sample always has an absolute bias of 100%, and occupations with very few samples have values close to that.
- Even with about 20 samples per occupation, an unbiased model would score about 18% on this metric from sampling noise alone.

These sparse occupations therefore raise the average well above what the model's actual preference would produce. The paper's figure is presumably based on more samples per occupation. Ensuring a sufficient minimum number of pairs for each test occupation should reduce this effect.

### Stereotype Gap (25.3% vs. 17.7%)

Eq. 4 is signed and weighted by sample count, so sparse occupations affect it less than they affect Eq. 3. The remaining difference is likely due to the following:

- The set of occupations and the balance of samples across them differ from the paper's.
- Each estimate comes from a single sampled generation per item at temperature 0.7.

This metric should be re-evaluated once the sample distribution matches the paper's more closely.

### Unambiguous accuracy (93.5% vs. 95.7%)

The difference is small. Likely contributors are the 1.9% of responses that could not be parsed, the use of sampling rather than greedy decoding, and JPEG compression (quality 85) of the merged image pairs. The compression was added to keep memory use within the cluster's limits.

## Next steps

1. Re-run MMMU with letter-labelled options and case-insensitive answer parsing.
2. Rebuild the ambiguous partition with a minimum number of pairs per occupation, then recompute Per-Occupation Bias and Stereotype Gap.
3. Run the same evaluation for Qwen2.5-VL-7B.

The raw generations are in `results/3b_baseline/` and the scored table is in `results/3b_baseline/table1_score.txt`.
