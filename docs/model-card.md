# Model card

| | |
|---|---|
| **What it is** | Multinomial logistic regression on TF-IDF of words, paths and changed lines. 0.8 MB, runs on NumPy |
| **Input** | Commit message, without its type, and unified diff. Either can be missing, but with code it is only sure when it has both |
| **Output** | Share of each of `feat`, `fix`, `docs`, `refactor`, `test` and `chore`, whether it is sure, and what weighed most |
| **Trained with** | 44,063 commits from 7,064 public projects ([CommitBench](https://huggingface.co/datasets/Maxscha/commitbench), CC BY-NC 4.0) |
| **Reproduce** | `uv run commit-type reproduce`. Fixed seeds; the corpus is checked against its SHA-256 |

## What it is for

Suggesting the type while you write a commit, and looking over a history that already has types. **It is not for** judging people by their commits, deciding by itself the version number of a release (it finds 25% of the features and does not see breaking changes), or commercial use, because of the licence of the data.

## Limits

- **It learned from commits with code** in JavaScript, Python, PHP, Go, Ruby and Java. Those with only documentation or only upkeep files are settled by [rules](../src/commit_type/files.py). With other languages it answers but never says it is sure.
- **It learned from short changes and messages in English**: CommitBench leaves out long diffs. With long ones it is less right.
- **“Right” means what the author wrote.** Two people often give the same commit different types; part of its errors are not errors.
- **It leans towards `fix`**, more than half of the corpus. It finds 91% of the fixes, 25% of the features and 18% of the refactors.
- **The first model finds more of the rare types** (macro-F1 0.54 against 0.48) at the cost of being wrong more often overall. If rare types matter more to you, train with `class_weight="balanced"`.
- `build` and `ci` come out as `chore`. It never answers `perf`, `revert` or `style`: there are too few to learn from.

## When it acts by itself

It writes the type only if it expects to be right at least 85% of the time, a limit chosen by us. In cross-validation, with limits set on other projects, it fulfils it: 85.0% on 33% of the commits. In [eight repositories that had no part in building it](other-repositories.md), 92% on 37%, and in the worst of them, 67%.

**Outside the corpus, it does not reach that limit with code.** Nine out of ten of those sure answers are for commits with only upkeep files, which a rule settles (right in 94%). Of the commits with code it is sure of 5%, and right in 72% of those 139. There it agrees with the author 54% of the time, no more than answering each repository's most common type.
