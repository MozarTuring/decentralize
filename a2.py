# use colab notebook to install packages is much faster and terminal on colab can not use gpu, so back to colab notebook
# at the beginning, did some experiments using the pretrained gpt2 tokenizer and gpt2 model architecture, due to unfamiliarity with apis.
!pip list

import torch
import numpy as np
import random
import os
from transformers import AutoTokenizer, GPT2LMHeadModel, TrainingArguments, Trainer
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
from tokenizers.normalizers import Sequence, NFKC
from transformers import PreTrainedTokenizerFast
from pathlib import Path
from transformers import GPT2Config
# Proceed with the training loop
import torch, gc
from torch.utils.data import DataLoader
import numpy as np # Import numpy for Metropolis weights
import wandb
from datetime import datetime

# After imports, add wandb initialization

os.environ["WANDB_CONSOLE"] = "off" 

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



ds = load_dataset("bentrevett/multi30k")


SAVE_DIR = Path("/content/drive/MyDrive/Colab Notebooks/decentralize/output/tokenizer-lm-bpe")
SAVE_DIR.mkdir(exist_ok=True, parents=True)

# corpus=ds['train']['en']
# # ---- config you might tweak ----
# VOCAB_SIZE = 10208         # 16k–50k common; 32k is a good start
# MIN_FREQUENCY = 2
# SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>"]  # causal-LM friendly

# def text_iterator(batch_size=1000):
#     buf = []
#     for ex in corpus:
#         t = ex
#         if t and t.strip():
#             buf.append(t)
#         if len(buf) >= batch_size:
#             yield "\n".join(buf)
#             buf = []
#     if buf:
#         yield "\n".join(buf)

# # ---- 2) define a byte-level BPE tokenizer ----
# tok = Tokenizer(models.BPE(unk_token="<unk>"))  # unk id will be learned; set via special tokens
# tok.normalizer = Sequence([NFKC()])            # light normalization; many GPT setups use none
# tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
# tok.decoder = decoders.ByteLevel()

# trainer = trainers.BpeTrainer(
#     vocab_size=VOCAB_SIZE,
#     min_frequency=MIN_FREQUENCY,
#     special_tokens=["<unk>"] + SPECIAL_TOKENS,  # ensure all get ids
#     show_progress=True,
# )

# # ---- 3) train from iterator (memory-efficient) ----
# tok.train_from_iterator(text_iterator(), trainer=trainer)

# # Optional: automatically append <eos> for single sequences during encoding
# tok.post_processor = processors.TemplateProcessing(
#     single="$A <eos>",
#     pair="$A <eos> $B:1 <eos>:1",
#     special_tokens=[
#         ("<eos>", tok.token_to_id("<eos>")),
#     ],
# )

# # ---- 4) save raw tokenizer JSON ----
# tok.save(str(SAVE_DIR / "tokenizer.json"))

# # ---- 5) wrap as PreTrainedTokenizerFast for Transformers ----
# hf_tok = PreTrainedTokenizerFast(
#     tokenizer_file=str(SAVE_DIR / "tokenizer.json"),
#     bos_token="<bos>",
#     eos_token="<eos>",
#     unk_token="<unk>",
#     pad_token="<pad>",
# )

# hf_tok.save_pretrained(SAVE_DIR.as_posix())

# # quick sanity checks
# print("Vocab size:", hf_tok.vocab_size)
# print(hf_tok("Hello world!"))

ctx_len=64
tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)

print(tokenizer("<bos> a tiny test <eos>", truncation=True, padding="max_length", max_length=64)
)
def prepare_lm_inputs(examples):
    examples["labels"] = examples["input_ids"].copy()
    return examples

def tokenize_function(examples):
    return tokenizer(examples["en"], truncation=True, padding="max_length", max_length=ctx_len)


gpt1_config = GPT2Config(
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
    vocab_size=tokenizer.vocab_size,      # Example vocab size (from GPT-2)
    n_positions=ctx_len,      # Example context size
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



train_ds = ds['train']
num_rows = len(train_ds)
subset_size = num_rows // 8

node_datasets = []
for i in range(8):
    start_index = i * subset_size
    end_index = (i + 1) * subset_size if i < 7 else num_rows
    node_datasets.append(train_ds.select(range(start_index, end_index)))

print(f"Total number of rows in train dataset: {num_rows}")
print(f"Size of each subset (approximately): {subset_size}")
print(f"Number of subsets created: {len(node_datasets)}")
for i, subset in enumerate(node_datasets):
    print(f"Subset {i+1} size: {len(subset)}")


# Re-apply tokenization and label preparation to each node's dataset
tokenized_node_datasets = []
for node_data in node_datasets:
    tokenized_data = node_data.map(tokenize_function, batched=True, remove_columns=["en", "de"])
    lm_data = tokenized_data.map(prepare_lm_inputs, batched=True)
    # Set the format to PyTorch tensors
    lm_data.set_format("torch")
    tokenized_node_datasets.append(lm_data)

# Now replace node_datasets with the processed datasets
node_datasets = tokenized_node_datasets


# Set the format to PyTorch tensors for each dataset in node_datasets
for node_data in node_datasets:
    node_data.set_format("torch")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_epochs = 12 # Define num_epochs again just in case

# Calculate Metropolis weights (re-calculated here for clarity within the training script)
num_nodes = 8
adjacency_matrix = np.zeros((num_nodes, num_nodes))
for i in range(num_nodes):
    adjacency_matrix[i, (i + 1) % num_nodes] = 1
    adjacency_matrix[i, (i - 1) % num_nodes] = 1

metropolis_weights = np.zeros((num_nodes, num_nodes))
degrees = np.sum(adjacency_matrix, axis=1)

for i in range(num_nodes):
    for j in range(num_nodes):
        if i == j:
            metropolis_weights[i, j] = 1 - np.sum([1 / (max(degrees[i], degrees[k]) + 1) for k in range(num_nodes) if adjacency_matrix[i, k] == 1 and i != k])
        elif adjacency_matrix[i, j] == 1:
            metropolis_weights[i, j] = 1 / (max(degrees[i], degrees[j]) + 1)
        else:
            metropolis_weights[i, j] = 0




node_dataloaders = []
node_batch_size = 64
for node_data in node_datasets:
    # Shuffle the dataloader each epoch for better training
    node_dataloaders.append(DataLoader(node_data, batch_size=node_batch_size, shuffle=True))

min_num_batches = len(node_dataloaders[0])
# Initialize momentum storage as lists instead of tuples

base_model = GPT2LMHeadModel(gpt1_config)

def run(alpha, beta):
    run_name = f"a{alpha:.2e}_b{beta:.2e}"
    wandb.init(
        project="decentralized-gpt",
        name=run_name,
        config={
            "alpha": alpha,
            "beta": beta,
            "num_nodes": num_nodes,
            "batch_size": node_batch_size,
            "epochs": num_epochs,
            "model_config": gpt1_config.to_dict()
        }
    )
    global_step = 0  # Add step counter
    node_models = []
    gc.collect()  # Clear GPU memory before creating models
    for _ in range(8):
        # Create new model with same architecture
        model = GPT2LMHeadModel(gpt1_config)
        # Copy parameters from base model
        model.load_state_dict(base_model.state_dict())
        model.to(device)  # Move model to device
        model.train()  # Set model to training mode
        node_models.append(model)

    # Verify models have identical parameters
    for i in range(1, len(node_models)):
        for p1, p2 in zip(node_models[0].parameters(), node_models[i].parameters()):
            assert torch.equal(p1, p2), f"Model {i} parameters differ from model 0"

    print(f"Number of models created: {len(node_models)}")

    current_node_grads_v = [[[torch.zeros_like(param) for _ in range(2)] for param in model.parameters()] for model in node_models]
    current_node_grads_y = [[[torch.zeros_like(param) for _ in range(2)] for param in model.parameters()] for model in node_models]
    current_node_grads_x = [[0 for param in model.parameters()] for model in node_models]

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}")
        iter_ls=[iter(node_dataloaders[i]) for i in range(num_nodes)]
        
        for _ in range(min_num_batches):
            gc.collect()

            # Simulate sequential gradient calculation at each node for the current batch
            loss_ls = []
            for node_index, node_model in enumerate(node_models):
                # Removed model.train() from here since it's now called at epoch start
                
                # Get the current batch for the node
                batch = next(iter_ls[node_index]) # Get the next batch from the dataloader

                # Move batch to device
                batch = {k: v.to(device) for k, v in batch.items()}

                # Forward pass
                outputs = node_model(**batch)
                loss = outputs.loss
                loss_ls.append(loss.item())

                # Backward pass
                node_model.zero_grad() # Zero out gradients before backward pass for the current batch
                loss.backward()

                for ind, param in enumerate(node_model.parameters()):
                    if param.grad is not None:
                        # Create new tensors for momentum updates
                        current_node_grads_v[node_index][ind][0] = current_node_grads_v[node_index][ind][1].clone()
                        current_node_grads_v[node_index][ind][1] = beta * current_node_grads_v[node_index][ind][1] + (1-beta) * param.grad
                        current_node_grads_x[node_index][ind] = param.data.clone()
            
            # Add wandb logging
            if global_step % 5 == 0:  # Log every 10 batches
                wandb.log({
                    "min_loss": min(loss_ls),
                    "max_loss": max(loss_ls),
                    "avg_loss": np.mean(loss_ls),
                }, step=global_step)

            global_step += 1  # Increment step counter

            with torch.no_grad(): # Ensure no gradient calculation during parameter update
                for param_index, param in enumerate(node_models[0].parameters()):
                    if param.grad is None:
                        continue
                    new_x = 0
                    for node_index in range(num_nodes):
                        # only after finishing the following loop, we can get new y for node_index
                        sum_weighted_gradients=0
                        
                        for other_node_index in range(num_nodes):
                            weight = metropolis_weights[node_index, other_node_index]
                            sum_weighted_gradients += weight*(current_node_grads_y[other_node_index][param_index][0] + current_node_grads_v[other_node_index][param_index][1]-current_node_grads_v[other_node_index][param_index][0])

                        current_node_grads_y[node_index][param_index][1] = sum_weighted_gradients.clone()
                    new_x_norm_ls = []
                    for node_index in range(num_nodes):
                        new_x = 0
                        tmp = list(node_models[node_index].parameters())
                        for other_node_index in range(num_nodes):
                            weight = metropolis_weights[node_index, other_node_index]
                            new_x += weight*(current_node_grads_x[other_node_index][param_index] - alpha * current_node_grads_y[other_node_index][param_index][1]/current_node_grads_y[other_node_index][param_index][1].norm())
                        new_x_norm_ls.append(new_x.norm())
                        tmp[param_index].data.copy_(new_x)
                    print(new_x_norm_ls) 


            # After updating all nodes for the current batch, we can zero out the gradients in the models
            for ind, node_model in enumerate(node_models):
                node_model.zero_grad()
                for param_index, param in enumerate(node_model.parameters()):
                    if param.grad is not None:
                        current_node_grads_y[ind][param_index][0] = current_node_grads_y[ind][param_index][1].clone()

    # At the end of the script
    wandb.finish()

for alpha in reversed([1e-4, 1e-3, 1e-2, 0.1, 1]):#, 10
    for beta in reversed([0.01, 0.2, 0.4, 0.6, 0.8, 0.99]):
        if alpha == 1 and beta == 0.99:
            continue
        print(f"Running with alpha={alpha}, beta={beta}")
        run(alpha, beta)
        # Clear GPU memory after each run
        torch.cuda.empty_cache()
        gc.collect()
        print("Cleared GPU memory and collected garbage.")
