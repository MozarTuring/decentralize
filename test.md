If you never call .backward(), no gradient computation is performed — but PyTorch will still track operations and keep intermediate results in memory in case you call .backward() later.

That’s why torch.no_grad() is helpful during inference: it tells PyTorch not to even track, saving memory and time.



```python
tokenizer = Tokenizer(BPE())
tokenizer.pre_tokenizer = Whitespace()
trainer = BpeTrainer(special_tokens=["[PAD]", "[BOS]", "[EOS]", "[UNK]"], vocab_size=10208)
tokenizer.train_from_iterator(corpus, trainer=trainer)
# should be called by tokenizer.encode() rather than tokenizer().
# enable truncation and padding
tokenizer.enable_truncation(max_length=5)
tokenizer.enable_padding(length=None)
```
