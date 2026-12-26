# Do the LLMs add anything to TF-IDF?

The same 200 test commits for every line, with a 95 % interval of the difference. Written by `python -m src.llm.voting_ensemble`.

| who decides                              |   accuracy |   macro F1 |   differs from TF-IDF | accuracy minus TF-IDF   |
|:-----------------------------------------|-----------:|-----------:|----------------------:|:------------------------|
| TF-IDF alone                             |      0.755 |      0.710 |                     0 | +0.000 to +0.000        |
| qwen2.5-coder:3b alone                   |      0.740 |      0.564 |                    64 | -0.090 to +0.060        |
| phi3.5:3.8b alone                        |      0.670 |      0.542 |                    66 | -0.160 to -0.010        |
| One vote each, four voters               |      0.780 |      0.608 |                    53 | -0.045 to +0.095        |
| Votes weighted by accuracy, three voters |      0.770 |      0.622 |                    32 | -0.040 to +0.070        |
| The same with TF-IDF counted twice       |      0.755 |      0.710 |                     0 | +0.000 to +0.000        |
