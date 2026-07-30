# Acceptance by draft position

This experiment measures how the probability of retaining a speculative draft
prefix changes with its relative position. It uses the 1,001-response
CodeAlpaca test split saved in `pacer/codealpaca_acceptance_dataset`.

For a branch with accepted-prefix length \(L\), the label at one-indexed draft
position \(j\) is

\[
    a_j = \mathbf{1}[L \ge j].
\]

The reported cumulative acceptance rate is the mean of \(a_j\) over branches
that contain position \(j\). It is therefore the probability that the whole
draft prefix remains correct through that position, not the isolated agreement
rate of token \(j\) after an earlier mismatch.

## Results

The test split contains 40,538 speculative branches and 1,780,363 token labels.
The cumulative acceptance rate falls from 79.9% at the first draft position to
48.8% at position 4, 30.5% at position 8, 16.5% at position 16, 7.9% at
position 32, and 5.2% at position 50.

This steep decay means that a single long fixed draft window frequently
performs work beyond the position at which the draft has already diverged,
motivating PACER's adaptive stopping policy.

## Reproduce

```bash
scripts/run_acceptance_by_position.sh
```

The bash runner first loads the Qwen2.5-0.5B drafter and reconstructs every
speculative trajectory against the saved exact Qwen2.5-3B target responses.
It then calls the plotting script to aggregate the branch-level acceptance
lengths by draft position and render the figure. It does not depend on the
precomputed hidden-state training dataset.

The target responses can themselves be reproduced with
`pacer.collect_target_responses` as described in `pacer/README.md`.

`acceptance_branches.csv` contains the collected trajectory branches,
`acceptance_by_position.csv` contains the observed and accepted branch counts
at each position, and the PNG and PDF files contain the corresponding plot.
When `acceptance_branches.csv` already exists, the runner skips model inference
and regenerates the aggregate CSV and figures directly from that file.
The plotting step can also be run by itself:

```bash
.venv/bin/python scripts/plot_acceptance_by_position.py
```
