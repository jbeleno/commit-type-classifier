# commit-type

Reads a Git commit, its message and its diff, and says what kind of change it is: `feat`, `fix`, `docs`, `refactor`, `test` or `chore`. Use it from the terminal, as a Git hook or in a web demo. It runs on your computer and sends nothing anywhere.

```console
$ git commit -am "handle an empty cart on checkout"
commit-type: maybe fix (87%), then feat (6%); your message stays as you write it

$ git commit -am "raise the minimum version of requests"
commit-type: wrote chore (91%), then fix (5%); to change it: git commit --amend

$ git log -2 --format=%s
chore: raise the minimum version of requests
handle an empty cart on checkout
```

With code it only suggests. It writes the type by itself when the commit changes nothing but lockfiles, CI or settings, because a rule settles that.

![The demo: a message, its diff and the type it suggests](docs/img/demo.png)

## Try it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). The model comes with the code (0.8 MB).

```bash
git clone https://github.com/jbeleno/commit-type-classifier.git
cd commit-type-classifier
uv tool install '.[demo]'    # puts `commit-type` in your terminal

commit-type suggest -m "handle an empty cart on checkout"
commit-type demo             # http://localhost:8501
```

Without the demo, `uv tool install .` only brings NumPy. To remove it all, `uv tool uninstall commit-type`.

## In your repository

| Command | What it does |
|---|---|
| `commit-type suggest` | The type of what you have staged. With `-m "…"` it reads the message too; with `--json`, for scripts |
| `commit-type hook install` | From then on, `git commit` tells you the type in the terminal. It only writes it when you use `-m` or `-F` and a rule settles it: just lockfiles, CI or settings |
| `commit-type hook remove` | Takes it out |
| `commit-type audit ~/shop --last 200` | Compares its answers with the types your team wrote: whether to trust it *in that repository* |
| `commit-type write` | Drafts the whole message with a local model of [Ollama](https://ollama.com). The type is still chosen by the classifier |

The hook adds a tenth of a second. Its suggestions never go into your message, nor does it change a type you wrote. It leaves merges, rebases and `--amend` alone, and only suggests where it cannot tell whether a commit is an `--amend`. It does not touch a hook you already have, and if it fails the commit goes on as if it were not there.

## How right it is

| Measured on | Right | Always the same answer |
|---|---|---|
| Eight public repositories that had no part in building it | **67%**, and 86% in its first two | 58% |
| Their commits with code, where no rule helps | 54% | 55% |
| 44,063 commits with code, in projects it never saw | **65.3%** [63.4 to 66.9] | 55.4% |

**The hook writes the type by itself in 34% of the commits of those eight repositories, and is right in 94% of them.** They are the ones that only change lockfiles, CI or settings, so it always writes `chore`. With code it only suggests: even in the 5% where the model is most certain, it is right in 72% of them, below the 85% we ask for to write. It takes most `feat` and `refactor` for a `fix`. It varies a lot by repository: run `commit-type audit` on yours before installing the hook.

Details, with intervals and where it fails: [evaluation](docs/evaluation.md), [other repositories](docs/other-repositories.md) and [model card](docs/model-card.md).

> **The first version announced 75%, and it was not so.** That figure came from an ensemble with LLMs on 200 commits, compared with a baseline measured on another 5,845. On the same 200, the baseline alone gets 75.5%, and the ensemble gives its same answer in all 200. Besides, 89% of the test commits were from projects also used to train. With projects it never saw, that baseline gets 67.8% on the five original types; the current model, 72.1%. The sixth type, `chore`, lowers the total because there is one more thing to be wrong about.

## Working on it

```bash
./check.sh                         # everything that has to pass: lint, types, tests and coverage
uv run commit-type reproduce       # trains, evaluates and writes model and report; about 10 minutes
uv run commit-type elsewhere /tmp/repositories   # the sixteen repositories; downloads 200 MB
```

[How it is organised and why](docs/architecture.md). The four networks and five LLMs that were compared before choosing are in [`experiments/`](experiments/README.md).

## Data and licence

The corpus, [`data/commits.parquet`](data/commits.parquet), comes from [CommitBench](https://huggingface.co/datasets/Maxscha/commitbench) (Schall, Czinczoll and de Melo, 2024), under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): **not for commercial use**. It keeps the commits with a Conventional Commits type, separates that type from the message and balances nothing.

## Course submission

Component 2 of the Artificial Intelligence course (USCO, May 2026). **Authors:** Jesús Beleño and Juan Forero. **Advisor:** Juan Antonio Castro Silva. The [document](docs/exports/documentation.pdf), the [slides](docs/exports/slides.pdf) ([PPTX](docs/exports/slides.pptx)) and the [diagrams](docs/diagrams/README.md) are as delivered and describe the code at [`eb7c311`](https://github.com/jbeleno/commit-type-classifier/tree/eb7c311); the [corrections](docs/documentation.md) go with them.
