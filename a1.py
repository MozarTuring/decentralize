# use colab notebook to install packages is much faster and terminal on colab can not use gpu, so back to colab notebook
# at the beginning, did some experiments using the pretrained gpt2 tokenizer and gpt2 model architecture, due to unfamiliarity with apis.
!pip install transformers torch -q 

import torch
import numpy as np
import random
import os

def set_seed(seed):
    """Set seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Random seed set to {seed}")

# Set a seed value
SEED = 42
set_seed(SEED)

from transformers import AutoTokenizer, GPT2LMHeadModel, TrainingArguments, Trainer
from datasets import load_dataset

ds = load_dataset("bentrevett/multi30k")

ctx_len=64

train tokenizer
corpus=ds['train']['en']
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
from tokenizers.normalizers import Sequence, NFKC
from transformers import PreTrainedTokenizerFast
from pathlib import Path

# ---- config you might tweak ----
VOCAB_SIZE = 10208         # 16k–50k common; 32k is a good start
MIN_FREQUENCY = 2
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]  # causal-LM friendly
SAVE_DIR = Path("tokenizer-lm-bpe")
SAVE_DIR.mkdir(exist_ok=True, parents=True)

# ---- 1) load/stream a text dataset ----
# replace with your dataset; 'text' column is assumed below
# ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

def text_iterator(batch_size=1000):
    buf = []
    for ex in corpus:
        t = ex
        if t and t.strip():
            buf.append(t)
        if len(buf) >= batch_size:
            yield "\n".join(buf)
            buf = []
    if buf:
        yield "\n".join(buf)

# ---- 2) define a byte-level BPE tokenizer ----
tok = Tokenizer(models.BPE(unk_token="<unk>"))  # unk id will be learned; set via special tokens
tok.normalizer = Sequence([NFKC()])            # light normalization; many GPT setups use none
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
tok.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    min_frequency=MIN_FREQUENCY,
    special_tokens=["<unk>"] + SPECIAL_TOKENS,  # ensure all get ids
    show_progress=True,
)

# ---- 3) train from iterator (memory-efficient) ----
tok.train_from_iterator(text_iterator(), trainer=trainer)

# Optional: automatically append <eos> for single sequences during encoding
tok.post_processor = processors.TemplateProcessing(
    single="$A <eos>",
    pair="$A <eos> $B:1 <eos>:1",
    special_tokens=[
        ("<eos>", tok.token_to_id("<eos>")),
    ],
)

# ---- 4) save raw tokenizer JSON ----
tok.save(str(SAVE_DIR / "tokenizer.json"))

# ---- 5) wrap as PreTrainedTokenizerFast for Transformers ----
hf_tok = PreTrainedTokenizerFast(
    tokenizer_file=str(SAVE_DIR / "tokenizer.json"),
    bos_token="<bos>",
    eos_token="<eos>",
    unk_token="<unk>",
    pad_token="<pad>",
    model_max_length=ctx_len,  # adjust to your LM context length
)

hf_tok.save_pretrained(SAVE_DIR.as_posix())

# quick sanity checks
print("Vocab size:", hf_tok.vocab_size)
print(hf_tok("Hello world!"))


from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("tokenizer-lm-bpe")

print(tokenizer("<bos> a tiny test <eos>", truncation=True, padding="max_length", max_length=64)
)
def prepare_lm_inputs(examples):
    examples["labels"] = examples["input_ids"].copy()
    return examples

def tokenize_function(examples):
    return tokenizer(examples["en"], truncation=True, padding="max_length", max_length=ctx_len)


tokenized_ds = ds.map(tokenize_function, batched=True, remove_columns=["en", "de"])
lm_dataset = tokenized_ds.map(prepare_lm_inputs, batched=True)

print(lm_dataset['train']['input_ids'][0])
print(lm_dataset['train']['labels'][0])

from transformers import GPT2Config

gpt1_config = GPT2Config(
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
    vocab_size=tokenizer.vocab_size,      # Example vocab size (from GPT-2)
    n_positions=tokenizer.model_max_length,      # Example context size
    n_embd=128,            # Hidden size / Embedding size
    n_layer=2,            # Number of transformer layers
    n_head=4,             # Number of attention heads
    attn_pdrop=0.1,        # Attention dropout
    embd_pdrop=0.1,        # Embedding dropout
    resid_pdrop=0.1,       # Residual dropout
    summary_type="attn",   # Default for GPT-2, often used
    summary_use_proj=True, # Default for GPT-2
    summary_activation=None, # Default for GPT-2
    summary_proj_to_arg=False, # Default for GPT-2
    summary_first_dropout=0.1, # Default for GPT-2
    scale_attn_weights=True, # Default for GPT-2
    fuse_bias_gelu=False, # Default for GPT-2
    bias=True, # Default for GPT-2
    # Assuming layer_norm_epsilon and other defaults are similar to GPT-2
)

print("GPT-1 Configuration created:")
print(gpt1_config)

# not decentralized training

model = GPT2LMHeadModel(gpt1_config)


from datetime import datetime
date_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

training_args = TrainingArguments(
    run_name=f"{date_str}",
    output_dir="./gpt1-multi30k",
    num_train_epochs=12,
    learning_rate=5e-5,
    per_device_train_batch_size=512,
    per_device_eval_batch_size=4,
    weight_decay=0.01,
    save_strategy="epoch",
    eval_strategy="epoch",
    logging_strategy="steps",
    logging_steps=10,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=lm_dataset["train"],
    eval_dataset=lm_dataset["validation"],
)

trainer.train()
