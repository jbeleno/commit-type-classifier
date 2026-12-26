# Evaluation

Written by `uv run commit-type reproduce`; not edited by hand.

On 44,063 commits from 7,064 projects, the model says the same type as the author **65.3%** of the time [63.4% to 66.9%]. The right type is one of its first two 85% of the time.

Upkeep commits (`build`, `chore` and `ci`) count as one type, `chore`. The corpus only has commits that touch code; how the tool does with whole repositories is in [other-repositories.md](other-repositories.md).

Every commit is judged by a model that never saw its project. Settings are chosen in an inner cross-validation, also by project. Brackets are 95 % bootstrap intervals that resample whole projects.

## Comparison

![Right answers of each model](img/comparison.svg)

| Model | Accuracy | Macro-F1 | In its first two | Log loss |
|---|---|---|---|---|
| Always “fix” | 55.4% [53.2% to 57.4%] | 0.119 [0.116 to 0.122] | 66.9% | 1.381 |
| Files and first verb | 61.4% [59.5% to 63.2%] | 0.304 [0.292 to 0.316] | 78.3% | 1.142 |
| Tokens, message only | 61.8% [59.9% to 63.3%] | 0.412 [0.400 to 0.424] | 79.9% | 1.080 |
| First published model | 60.6% [59.3% to 61.9%] | 0.537 [0.525 to 0.549] | 81.6% | 1.082 |
| **Tokens, message and diff** | 65.3% [63.4% to 66.9%] | 0.483 [0.471 to 0.495] | 85.0% | 0.944 |

- Against the first published model, the served one gains 4.7 points of accuracy [3.5 to 5.8]. The published one weighs every type the same, so it finds more of the rare ones (better macro-F1) and is wrong more often.
- On the task as it was first published, five types and 38,965 commits, the first model gets 67.8% on projects it never saw, not the 70.9% it announced; the served one, 72.1%.
- With a random split, where the projects of the test are also in training, the served model would show 68.1%. The difference is what it learns about the projects, not about the commits.
- With the diff alone, before there is a message, it is right 61.1% of the time.

## Type by type

“Right when said” is the share of its answers that match the author; “found”, the share of the author's that it finds.

| Type | Commits | Right when said | Found | F1 |
|---|---|---|---|---|
| `feat` | 4,502 | 55% | 25% | 0.34 |
| `fix` | 24,402 | 68% | 91% | 0.77 |
| `docs` | 1,635 | 66% | 41% | 0.51 |
| `refactor` | 4,327 | 53% | 18% | 0.27 |
| `test` | 4,099 | 64% | 68% | 0.66 |
| `chore` | 5,098 | 54% | 26% | 0.35 |

What it says (columns) for each type declared by the author (rows):

| | `feat` | `fix` | `docs` | `refactor` | `test` | `chore` |
|---|---|---|---|---|---|---|
| `feat` | 25% | 67% | 1% | 2% | 2% | 3% |
| `fix` | 2% | 91% | 1% | 1% | 3% | 2% |
| `docs` | 4% | 47% | 41% | 1% | 1% | 6% |
| `refactor` | 4% | 70% | 1% | 18% | 4% | 3% |
| `test` | 1% | 26% | 0% | 1% | 68% | 4% |
| `chore` | 3% | 55% | 3% | 4% | 10% | 26% |

## Could it act by itself?

With code, the hook only suggests. This is what it would get if it wrote the type from some probability on. To be right 85% of the time, which is a choice, the limit is 76%: with limits chosen on other folds, 33% of the commits reach it, and it is right on 85.0% of them. In [other repositories](other-repositories.md) that limit is not enough, and that is why it does not write.

![Right answers against commits answered](img/coverage.svg)

Its probabilities are off by 0.9 points on average.

## Where it fails

“Always the same” is what answering the most common type of that group would get. Groups with fewer than 300 commits are left out.

| | Group | Commits | Accuracy | Always the same |
|---|---|---|---|---|
| Lines changed | 1–2 | 16,125 | 67.3% | 60.3% |
| Lines changed | 3–5 | 12,337 | 64.7% | 56.5% |
| Lines changed | 6–10 | 9,821 | 64.0% | 53.8% |
| Lines changed | 11+ | 5,780 | 63.1% | 42.1% |
| Words in the message | 1–4 | 8,873 | 55.9% | 43.2% |
| Words in the message | 5–8 | 20,445 | 65.3% | 55.4% |
| Words in the message | 9+ | 14,745 | 71.0% | 62.7% |
| Language | go | 3,108 | 67.1% | 51.5% |
| Language | java | 1,282 | 63.9% | 60.5% |
| Language | js | 27,974 | 63.7% | 53.9% |
| Language | php | 3,858 | 70.5% | 65.8% |
| Language | py | 6,397 | 68.2% | 57.2% |
| Language | rb | 1,393 | 65.9% | 51.9% |
