# Architecture

```mermaid
flowchart LR
    subgraph inputs[Where commits come from]
        git[git.py<br>staged changes, history]
        text[a message and a diff]
    end
    subgraph core[Deciding the type]
        diff[diff.py<br>files and lines] --> files[files.py<br>what each file is for]
        files -->|only docs or upkeep| model
        files --> features[features.py<br>tokens] --> model[model.py<br>weights × tokens]
        weights[(model.npz)] --> model
    end
    subgraph outputs[Who uses it]
        cli[cli.py]
        hook[hook.py<br>prepare-commit-msg]
        audit[audit.py]
        demo[app/<br>four views]
        llm[llm/<br>writes the words]
    end
    git --> diff
    text --> diff
    model --> cli & hook & audit & demo & llm
    corpus[(commits.parquet)] --> training[training/<br>reproduce] --> weights
    training --> report[evaluation.md]
```

- **Using it only needs NumPy.** The model is a logistic regression: one table of weights per type and one per token, saved as plain arrays. Loading it runs no code from the file, unlike a pickled scikit-learn model, and starting takes a fraction of a second, which matters in a hook that runs on every commit.
- **Training and serving share the code that reads a commit.** `diff.py`, `files.py` and `features.py` are the only place where a commit becomes tokens, so both see the same thing. A test trains with scikit-learn and checks that `model.py` gives the same probabilities.
- **The classifier decides the type, the LLM only writes.** In the course experiments the best LLM put the right type 36 % of the time when writing the message, so `llm/write.py` asks it only for the words and puts the type of the classifier.
- **The rules come first only where the model has nothing to say.** The corpus has no commits without code, so `files.py` settles those with only documentation or only upkeep files. With code the model answers and the author decides: the limit that made it right 85% of the time on the corpus [did not hold elsewhere](other-repositories.md).
- **The hook never stops a commit.** Any failure leaves the message as it was. It only writes when a rule settles the type; otherwise it says what it thinks in the terminal. Not in a comment of the message: Git keeps those with some values of `--cleanup`, which it does not tell the hook. Nor does it say that a commit is an `--amend`, where what is staged is only a part: `amending.py` reads it from the running `git` command, and if it cannot, the hook does not write.

`training/` and `app/` load pandas, scikit-learn and Streamlit, and are optional extras. [`experiments/`](../experiments/README.md) keeps the networks and LLM tests of the course with their own environment; nothing in `src/` imports it.
