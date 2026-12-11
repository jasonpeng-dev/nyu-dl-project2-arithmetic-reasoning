---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
---

# Final01 LoRA adapter (`grpo_step_50`)

This is the single adapter used for every reported number and for `submission/submission.csv`.

| | |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` (not included; downloaded from Hugging Face at run time) |
| Selected checkpoint | `grpo_step_50`: GRPO step 50, continued from the SFT adapter `qvo_epoch2` |
| LoRA | q_proj, v_proj, o_proj; rank 9, alpha 18, dropout 0, no bias, no other trainable modules |
| Trainable parameters | **995,328** (cap: 1,000,000); 144 tensors = 24 layers × 3 modules × (A, B) |
| Weights | `adapter_model.safetensors`, float32 |
| Prompt | `final01` (`prompts.py`): one fixed text; only the expression is substituted |
| Decoding | one greedy completion (`do_sample=False`), at most 128 new tokens, `repetition_penalty=1.0` |
| Parser | the official `reward.parse_answer` (the last line must be `FINAL: <integer>`) |
| Validation | 298/300 = 99.33% (easy 100/100, medium 100/100, hard 98/100) |

`inference_config.json` stores the prompt name, the token limit and the repetition penalty. `inference.py`
reads them from this folder, so validation and test inference use exactly these settings.

The PEFT-generated model-card template that came with the run output was replaced by this description.
`adapter_model.safetensors`, `adapter_config.json` and `inference_config.json` are byte-identical to the run
output. Their SHA256 hashes are in `../MANIFEST.json`.

```bash
# validation accuracy with this adapter (needs a CUDA GPU and the course CSVs in the repo root)
python inference.py --adapter adapter --data validation.csv --out-dir outputs/validation --batch 32
# submission from this adapter
python inference.py --adapter adapter --data test.csv --out-dir outputs/test --batch 32
```
