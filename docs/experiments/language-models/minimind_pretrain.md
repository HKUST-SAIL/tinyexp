# Train MiniMind, a small language model, to finish a sentence

[Experiment](https://github.com/HKUST-SAIL/tinyexp/blob/dev/tinyexp/examples/language_models/minimind/minimind_pretrain_exp.py) · [Upstream implementation](https://github.com/jingyaogong/minimind/tree/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98)

**How would you finish “The sun rises in the…”?** You might guess “east.” A language model makes a similar prediction. It adds one piece of text at a time and uses what it just wrote to predict the next piece.

[MiniMind](https://github.com/jingyaogong/minimind) is a small language model by Jingyao Gong and contributors. TinyExp adapts their training code under the [Apache License 2.0](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/LICENSE). You'll train the model in two stages.

1. **Continue text.** Give the model short passages and let it practice predicting what comes next. This is **pretraining**. The result is called a **base model**.
2. **Answer questions.** Keep training the same model on examples like “Where does the sun rise?” and “In the east.” Learning from example answers is called **supervised fine-tuning (SFT)**.

The 32 bundled passages are enough to see the predictions change. After training, the model still continued `太阳从东方` (“The sun, from the east…”) with just `，。`. Let's see how its score can improve while its writing still makes little sense.

## Train and evaluate

Training needs one BF16-capable CUDA GPU. Evaluation runs on CPU. If you only have a CPU, try [predicting the next character with Tiny GPT](tiny_gpt.md).

Open a terminal in the repository root with a fresh Python 3.12 environment and CUDA PyTorch. After installing the dependencies, use `mode=help` to see the settings, then train and evaluate. Training starts from random parameters and runs offline.

```bash
python -m pip install -e ".[pytorch]" "transformers==4.57.6" "datasets==3.6.0"
export CUDA_VISIBLE_DEVICES=0
python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp mode=help
python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp launcher=mp
OMP_NUM_THREADS=2 python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp mode=eval
```

## Read the results

Open `output/minimind_pretrain_exp/`. The file `log.txt` records training progress and sample completions. The checkpoint file `last.ckpt` saves progress, including the numbers the model learned, called **weights**. You'll use that file to teach the model to answer questions.

The model reads the 32 English and Chinese passages twice, four at a time, for 16 updates. Evaluation tests the model before and after training on six other passages.

- **Check the predictions.** Validation loss (`val_loss`) fell from 8.97 to 7.18. On average, the model assigned higher probability to the text that actually came next. Perplexity (`ppl`) is `exp(val_loss)`. Lower is better for both scores on the same passages.
- **Read the completion.** When writing, the model picks the most likely piece of text and continues from its own output. It can get better at predicting punctuation in a passage and still write a string of commas. Try adding `prompt="Spring"` to the evaluation command to change the opening.

## Use your own passages

Save one passage per line in a JSONL file, for example `{"text":"The wind blew across the lake."}`. Use separate files for training and evaluation. The next section shows how to specify their paths.

The bundled tokenizer splits text into small pieces called **tokens**. Each passage gets up to `max_seq_len - 2` tokens, leaving room for a beginning marker (BOS) and an end marker (EOS). The model predicts the text and the end marker. The average loss excludes padding added to make passages the same length.

## Check a small upstream sample

Take the first 256 KiB of `pretrain_t2t_mini.jsonl` from the [MiniMind dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset). Lines 1–256 are for training and lines 257–288 for validation. You can also supply your own two JSONL files.

```bash
curl -fL --range 0-262143 --max-filesize 524288 https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl -o mini.part
head -n 256 mini.part > train.jsonl
sed -n '257,288p' mini.part > val.jsonl
python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp exp_name=mini \
    dataloader_cfg.data_path=train.jsonl dataloader_cfg.max_seq_len=340 \
    dataloader_cfg.train_batch_size_per_device=8 train_cfg.accumulation_steps=3 \
    train_cfg.epochs=1 train_cfg.save_interval=4
OMP_NUM_THREADS=2 python -m tinyexp.examples.language_models.minimind.minimind_pretrain_exp exp_name=mini mode=eval \
    dataloader_cfg.val_path=val.jsonl dataloader_cfg.max_seq_len=340 dataloader_cfg.train_batch_size_per_device=8
```

Each update combines up to three microbatches (24 texts). The last 16 texts still get an update. Microbatches contribute in proportion to their valid target counts. Clipping, the cosine schedule and checkpoint intervals all use optimizer steps. To resume, append `resume_from=./output/mini/last.ckpt` to the original training command with the same data, seed and settings. On a larger corpus, a batch of 8 with 32 accumulation steps gives up to 256 texts per update.

| Training set | Updates | Validation targets | Loss, random → trained | Perplexity, random → trained | Training time | Peak GPU allocation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bundled 32 | 16 | 105 | 8.9683 → 7.1755 | 7850.04 → 1306.97 | 6.55 s | 1.25 GiB |
| Upstream 256 | 11 | 5494 | 8.8809 → 7.4976 | 7193.00 → 1803.78 | 6.84 s | 2.41 GiB |

Both runs used one RTX 4080, PyTorch 2.11.0, BF16 and seed 42, in order in one process. Times cover training `Exp.run()` including loading and saving. Evaluation ran separately. The second run processed 51,596 targets at about 7,547 targets/s. Compare within each row because the validation sets differ.

All 288 token and label sequences matched the pinned upstream dataset. With deterministic algorithms and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, resuming at update 4 produced identical weights and optimizer state at update 11. Default CUDA kernels can give small differences. In a separate check on the first 24 texts, batch 8 with accumulation disabled, all parameters matched the upstream model after three updates. With accumulation enabled, TinyExp weights by token count while upstream averages microbatch losses equally.

## Teach the model to answer questions

`BASE` points to the base model you just trained. For the upstream subset, set `BASE=./output/mini/last.ckpt`. First, supervised fine-tuning (SFT) teaches the model to imitate the assistant's replies in four conversations. Next, show it two replies to the same question and indicate which one is better. This method is called direct preference optimization (DPO). Each command uses `model_cfg.pretrain_path` to load the model saved in the previous step.

```bash
BASE=./output/minimind_pretrain_exp/last.ckpt
python -m tinyexp.examples.language_models.minimind.minimind_sft_exp exp_name=local_sft model_cfg.pretrain_path="$BASE"
SFT=./output/local_sft/last.ckpt
python -m tinyexp.examples.language_models.minimind.minimind_dpo_exp exp_name=local_dpo model_cfg.pretrain_path="$SFT"
python -m scripts.compare_minimind --local-only --plain-text --prompt 太阳从东方 "$BASE" "$SFT" ./output/local_dpo/last.ckpt
python -m scripts.compare_minimind --local-only "$BASE" "$SFT" ./output/local_dpo/last.ckpt
```

The first comparison uses BOS and a text prefix. The second uses the chat template. Both read only local checkpoints. In the 256-text run, we trained SFT for five updates, then branched into DPO, PPO and GRPO. The weights changed in each branch, but all five checkpoints continued `太阳从东方` with commas up to the token limit. The short run checks the handoff. Fluent generation needs more training.

You can also pass the same `$SFT` to [LoRA, PPO or GRPO](minimind.md). The PPO and GRPO examples use a reward model. The [tool example](minimind.md#train-with-a-tool) checks the answer locally. Omitting `model_cfg.pretrain_path` selects the published weights in downstream examples.
