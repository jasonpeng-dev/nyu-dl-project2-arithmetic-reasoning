# Acknowledgments, citations and tool disclosure

## Course material

The task, data, starter code (`baseline.py`, `reward.py`, the official prompt and parser) and rules come from the
NYU Deep Learning (Fall 2026) Project 2 starter kit. `baseline.py` and `reward.py` are unchanged. The course data
is not redistributed here (see `data/README.md`).

## Papers and software

- **LoRA.** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu
  Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. arXiv:2106.09685.
- **GRPO / DeepSeekMath.** Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang,
  Mingchuan Zhang, Y. K. Li, Y. Wu, Daya Guo. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open
  Language Models.* arXiv:2402.03300, 2024.
- **Qwen2.5.** Qwen Team (An Yang et al.). *Qwen2.5 Technical Report.* arXiv:2412.15115, 2024. Model:
  `Qwen/Qwen2.5-0.5B-Instruct` on Hugging Face.
- **Hugging Face PEFT.** Sourab Mangrulkar, Sylvain Gugger, Lysandre Debut, Younes Belkada, Sayak Paul, Benjamin
  Bossan. *PEFT: State-of-the-art Parameter-Efficient Fine-Tuning methods.* https://github.com/huggingface/peft
  (version 0.15.2 used).
- **Hugging Face TRL.** Leandro von Werra, Younes Belkada, Lewis Tunstall, Edward Beeching, Tristan Thrush, Nathan
  Lambert, Shengyi Huang, Kashif Rasul, Quentin Gallouédec. *TRL: Transformer Reinforcement Learning.*
  https://github.com/huggingface/trl (version 0.18.1 used; `GRPOTrainer`).
- **Hugging Face Transformers.** Thomas Wolf et al. *Transformers: State-of-the-Art Natural Language Processing.*
  EMNLP 2020 (System Demonstrations). Version 4.52.4 used.
- **Teaching Arithmetic to Small Transformers.** Nayoung Lee, Kartik Sreenivasan, Jason D. Lee, Kangwook Lee,
  Dimitris Papailiopoulos. ICLR 2024. arXiv:2307.03381. Code: https://github.com/lee-ny/teaching_arithmetic (MIT).
  The main inspiration for the scratchpad format: intermediate steps make arithmetic learnable for small models.

## Public GitHub repositories consulted

These were read for design ideas only. **No code was copied from any of them.** Four of them have no license file,
which is one more reason not to copy their code. Every idea that was used was re-implemented here and
unit-tested. Details, including what was and was not adopted, are in [`REFERENCES.md`](REFERENCES.md).

| Repository | License | Used for |
|---|---|---|
| https://github.com/naumov-alex/reasoning | none found | separate correctness/format rewards; a reward-hacking lesson behind the tiny structure reward |
| https://github.com/Vivek-Chaudhari30/GRPO-Zero | none found | zero-variance groups give no gradient (motivates screening) |
| https://github.com/DrEternity/gsm8k-post-training | none found | SFT → 8-sample screening → G=16 GRPO, beta 0, lr 5e-6, frequent checkpoints |
| https://github.com/abhishuoza/GRPO_Qwen | none found | multi-component reward functions logged separately; cosine schedule |
| https://github.com/lee-ny/teaching_arithmetic | MIT | intermediate-step data format for arithmetic |
| https://github.com/huggingface/trl (v0.18.1) | Apache-2.0 | `GRPOTrainer` behaviour, checked in the installed source |

## AI coding and writing assistants

AI assistants were used as tools during this project. They are not authors.

Anthropic Claude Code assisted with implementation, refactoring, testing, and repository preparation. OpenAI
ChatGPT/Codex assisted with experimental planning, rule interpretation, result analysis, and report planning. The
final experiments were launched by the author, model selection followed the saved validation results, and the
author takes responsibility for the submitted code and results.

Every reported metric comes from the saved run outputs in `results/`. The exceptions are the Kaggle Public and
Private leaderboard accuracies and the final rank, which are recorded in `results/kaggle_leaderboard.json`.
