# On other repositories

Written by `uv run commit-type elsewhere`; not edited by hand.

The corpus only has commits that touch code in JavaScript, Python, PHP, Go, Ruby or Java. This is what happens with the latest 600 commits of public repositories that are not in it, which also change documentation, lockfiles and other languages. The type each author declared is hidden from the tool and compared with its answer.

**New to the tool.** On these eight, which had no part in building it, it agrees with the author **67%** of the time; one of its first two answers is right 86%. The hook writes the type by itself in 34% of the commits, and is right in **94%** of those. Those are totals; the repository matters a lot, and in 2 of the eight, answering always its most common type would have agreed more often.

| Repository | Commits with a type | Agrees | Always the same | Written | Right when written |
|---|---|---|---|---|---|
| [GoogleCloudPlatform/cloud-sql-proxy](https://github.com/GoogleCloudPlatform/cloud-sql-proxy/tree/f3f4283a67fd) | 361 | 55% | 60% | 34% | 66% |
| [conventional-changelog/commitlint](https://github.com/conventional-changelog/commitlint/tree/0d6e3c12db7b) | 578 | 89% | 80% | 79% | 97% |
| [googleapis/python-storage](https://github.com/googleapis/python-storage/tree/ab4997ce0f7b) | 543 | 58% | 55% | 24% | 99% |
| [iamkun/dayjs](https://github.com/iamkun/dayjs/tree/5dbb6d880be9) | 585 | 62% | 54% | 17% | 97% |
| [jdx/mise](https://github.com/jdx/mise/tree/0390ac454c75) | 537 | 61% | 47% | 10% | 79% |
| [litestar-org/litestar](https://github.com/litestar-org/litestar/tree/ea155a784108) | 598 | 68% | 37% | 30% | 97% |
| [open-policy-agent/gatekeeper](https://github.com/open-policy-agent/gatekeeper/tree/6b00df1fee32) | 600 | 76% | 82% | 62% | 99% |
| [vitest-dev/vitest](https://github.com/vitest-dev/vitest/tree/6dcac14e55bd) | 597 | 64% | 51% | 11% | 91% |

**That total hides two very different things.** The hook only writes the type of commits with nothing but upkeep files, which a rule settles. Where there is code the model decides, and there it agrees 54% of the time, about the same as answering each repository's most common type (55%), which you would have to know beforehand; always “fix” gets 48%.

**Why it does not write with code.** On the corpus, a limit on the probability was enough to be right 85% of the time ([evaluation](evaluation.md)). Here 5% of the commits with code reach it, and it is right in 72% of those 139. So with code the hook only suggests.

| In those eight, what the commit changes and who settles it | Commits with a type | Agrees | Always the same | Written | Right when written |
|---|---|---|---|---|---|
| Only upkeep, such as lockfiles and CI: a rule | 1,483 | 94% | 94% | 100% | 94% |
| Only documentation: a rule | 339 | 50% | 82% | 0% | – |
| Code, alone or with other files: the model | 2,577 | 54% | 55% | 0% | – |

**Used to design the tool.** The rules for commits without code came from looking at these, so their figures flatter it a little.

| Repository | Commits with a type | Agrees | Always the same | Written | Right when written |
|---|---|---|---|---|---|
| [charmbracelet/bubbletea](https://github.com/charmbracelet/bubbletea/tree/5fa601554ac5) | 580 | 66% | 38% | 27% | 95% |
| [cocogitto/cocogitto](https://github.com/cocogitto/cocogitto/tree/d792717702f5) | 600 | 56% | 35% | 25% | 84% |
| [folke/lazy.nvim](https://github.com/folke/lazy.nvim/tree/bd97f99410c0) | 598 | 47% | 53% | 6% | 94% |
| [go-kratos/kratos](https://github.com/go-kratos/kratos/tree/2ccf471139c3) | 494 | 75% | 42% | 35% | 95% |
| [googleapis/release-please](https://github.com/googleapis/release-please/tree/709df69c7060) | 594 | 75% | 48% | 39% | 90% |
| [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph/tree/b792412387b6) | 507 | 74% | 55% | 47% | 97% |
| [orhun/git-cliff](https://github.com/orhun/git-cliff/tree/39ddd9234954) | 598 | 68% | 47% | 48% | 83% |
| [vuejs/pinia](https://github.com/vuejs/pinia/tree/963a3cf4ec8b) | 562 | 68% | 40% | 23% | 87% |

- *Agrees*: of the commits whose type it can answer. `build` and `ci` count as `chore`.
- *Always the same*: what answering that repository's most common type would get.
- *Written*: share of all the commits with a type where the hook would write it by itself. *Right when written* counts as mistakes the types it never answers, such as `perf`.
