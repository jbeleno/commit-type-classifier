# Model card

| | |
|---|---|
| **What it is** | Multinomial logistic regression on TF-IDF of words, paths and changed lines. 0.8 MB, runs on NumPy |
| **Input** | Commit message, without its type, and unified diff. Either can be missing |
| **Output** | Share of each of `feat`, `fix`, `docs`, `refactor`, `test` and `chore`, whether the hook writes it, and what weighed most |
| **Trained with** | 44,063 commits from 7,064 public projects ([CommitBench](https://huggingface.co/datasets/Maxscha/commitbench), CC BY-NC 4.0) |
| **Reproduce** | `uv run commit-type reproduce`. Fixed seeds; the corpus is checked against its SHA-256 |

## What it is for

Suggesting the type while you write a commit, and looking over a history that already has types. **It is not for** judging people by their commits, deciding by itself the version number of a release (it finds 25% of the features and does not see breaking changes), or commercial use, because of the licence of the data.

## Limits

- **It learned from commits with code** in JavaScript, Python, PHP, Go, Ruby and Java. Those with only documentation or only upkeep files are settled by [rules](../src/commit_type/files.py). With other languages it answers, but it never read them.
- **It learned from short changes and messages in English**: CommitBench leaves out long diffs. With long ones it is less right.
- **“Right” means what the author wrote.** Two people often give the same commit different types; part of its errors are not errors.
- **It leans towards `fix`**, more than half of the corpus. It finds 91% of the fixes, 25% of the features and 18% of the refactors.
- **The first model finds more of the rare types** (macro-F1 0.54 against 0.48) at the cost of being wrong more often overall. If rare types matter more to you, train with `class_weight="balanced"`.
- `build` and `ci` come out as `chore`. It never answers `perf`, `revert` or `style`: there are too few to learn from.

## When it acts by itself

**Only when a rule settles the type**: the commit changes nothing but lockfiles, CI or settings. Then the hook writes `chore`. In [eight repositories that had no part in building it](other-repositories.md) that is 34% of the commits, and it is right in 94% of them; in the worst repository, 66%.

**With code it only suggests**, and never touches the message. We ask for being right 85% of the time to write without asking. In cross-validation a limit on the probability fulfils it: 85.0% on 33% of the commits. Outside the corpus it does not: 5% of the commits with code reach that limit, and it is right in 72% of those 139. There it agrees with the author 54% of the time, no more than answering each repository's most common type.

Commits with only documentation are a suggestion too: the rule says `docs`, but in the repositories it was designed with, authors write that in 75% of them.
