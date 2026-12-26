# LLMs asked to choose the type

Each LLM reads the message and the diff of the same 200 test commits, drawn as they come, and
answers one of `feat`, `fix`, `docs`, `refactor`, `test`. Temperature 0, seed 42.

| model                            | strategy   | sample   |   n | accuracy   |   macro_F1 |   weighted_F1 | parse fail   |   p50 ms |
|:---------------------------------|:-----------|:---------|----:|:-----------|-----------:|--------------:|:-------------|---------:|
| qwen2.5-coder:3b                 | rag        | natural  | 200 | 74.0%      |     0.5639 |        0.719  | 0.0%         |     1684 |
| phi3.5:3.8b-mini-instruct-q4_K_M | rag        | natural  | 200 | 67.0%      |     0.5422 |        0.67   | 1.0%         |     3106 |
| qwen2.5-coder:1.5b               | rag        | natural  | 200 | 66.0%      |     0.2276 |        0.55   | 0.0%         |      829 |
| phi3.5:3.8b-mini-instruct-q4_K_M | json_mode  | natural  | 200 | 43.0%      |     0.4373 |        0.4776 | 0.0%         |      962 |
| llama3.2:3b-instruct-q4_K_M      | rag        | natural  | 200 | 42.5%      |     0.2787 |        0.4497 | 0.0%         |     1796 |

How they compare with TF-IDF on those same commits, alone and voting: [ensembles.md](ensembles.md).
