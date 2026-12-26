# Experiments

What was tried before settling on the model in [`src/commit_type`](../src/commit_type): four networks and five local LLMs, measured on the same commits. Nothing here is needed to use `commit-type`. It has its own environment (about 2.5 GB, Python 3.11 or 3.12) so that the main package stays small.

```bash
cd experiments
make install    # TensorFlow, PyTorch and Transformers
make votes      # do the LLMs add anything? Reads stored answers, takes a second
make compare    # table of the networks, from their stored reports
make networks   # trains everything again: hours without a GPU
make llm        # asks the LLMs again: needs Ollama and the models in scripts/llm_classify_sweep.py
```

## What came out

**Networks**, on the 5,845 test commits ([table](models_saved/reports/comparison.md)): none of them beats TF-IDF with a logistic regression (macro F1 0.663). CodeBERT and DistilBERT, fine-tuned with 5,000 commits, stay at 0.58 and 0.55. Mixing the four with weights chosen on validation gains 0.006, for 2.5 GB of dependencies.

**LLMs choosing the type**, on 200 test commits ([table](models_saved/reports/llm_classify/comparison.md)): the best, `qwen2.5-coder:3b` with similar commits as examples, reaches 74 % against 75.5 % for TF-IDF on the same 200, takes 1.7 s per commit and rarely finds the less common types (macro F1 0.56 against 0.71).

**LLMs voting with TF-IDF** ([table](models_saved/reports/llm_classify/ensembles.md)): no vote is better than TF-IDF alone beyond what chance explains with 200 commits. Counting TF-IDF twice gives it more weight than the other two together, so the LLMs never change an answer.

**LLMs writing the message** from the diff alone, on 50 commits ([table](models_saved/reports/llm/comparison.md)): they put the right type 36 % of the time at best. That is why `commit-type write` takes only the words from the LLM.

These figures come from a random split: 89 % of the test commits belong to projects also seen in training, so they serve to compare models with each other, not to know what to expect on a new repository. That is measured in [docs/evaluation.md](../docs/evaluation.md).

## Data

`src/data/build.py` rebuilds [`data/commits.parquet`](../data/commits.parquet) from [CommitBench](https://huggingface.co/datasets/Maxscha/commitbench) and says whether it matches the published file.
