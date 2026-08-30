# The Complete Transformer Learning Plan
**From RNNs to Modern LLMs — Concept → Types → Code**

> **Guiding Principle:** History first → Concept → Types/Variants → Code. Never touch code before the concept is clear. Each thing you learn should make the next thing feel obvious.

---

## Prerequisites (You already have these ✅)
- [ ] Python, PyTorch, ML/DL basics, Neural networks, Backpropagation

---

---

# ERA 0 — Mathematical Foundations
> These are the building blocks used constantly inside attention. Learn them first so they feel like second nature when you hit the attention formula.

---

## - [ ] Phase 0.1 — Vectors, Matrices & Dot Products

**Concept:**
- [ ] What a vector is in the context of ML (a list of numbers representing something)
- [ ] Matrix multiplication — the engine behind every layer in a transformer
- [ ] The dot product as a similarity measure — two vectors pointing in the same direction = high dot product
- [ ] Transpose operation — why `Q @ K.T` works the way it does
- [ ] Shape tracking — always know what shape your tensors are at every step

**Why it matters for transformers:**
The entire attention formula `Q @ K.T` is a batched dot product. If this feels unfamiliar, attention will feel like magic instead of math.

**References:**
- [ ] 📺 **3Blue1Brown — "Essence of Linear Algebra" (YouTube playlist)** — the single best visual introduction to vectors and matrices. Watch chapters 1–9. https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab
- [ ] 📺 **3Blue1Brown — "Essence of Calculus"** — optional but helps with understanding gradients later. https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr

**You're done when:** You can multiply two matrices by hand and explain what the result means geometrically.

---

## - [ ] Phase 0.2 — Softmax

**Concept:**
- [ ] Softmax converts a list of raw scores (logits) into probabilities that sum to 1
- [ ] Formula: `softmax(x_i) = exp(x_i) / sum(exp(x_j))`
- [ ] Why exp? It amplifies differences — the highest score gets a disproportionately large probability
- [ ] Temperature: dividing scores before softmax controls how "peaked" the distribution is
- [ ] Numerical stability: why we subtract the max before exp

**Why it matters for transformers:**
Softmax appears in two critical places — inside the attention formula (converting attention scores to weights) and at the output head (converting logits to next-token probabilities).

**References:**
- [ ] 📺 **StatQuest — "Softmax, clearly explained" (YouTube)** — 8 minutes, crystal clear. Search: "StatQuest softmax"
- [ ] 📖 **CS231n Notes on Softmax** — https://cs231n.github.io/linear-classify/#softmax

**You're done when:** You can implement softmax from scratch in NumPy and explain why the probabilities sum to 1.

---

## - [ ] Phase 0.3 — Cross-Entropy Loss

**Concept:**
- [ ] How do we measure how wrong a model's prediction is?
- [ ] Cross-entropy = `-log(probability assigned to the correct answer)`
- [ ] If the model is confident and correct → low loss. Confident and wrong → very high loss.
- [ ] Why log? It's convex, differentiable, and penalises overconfident wrong answers heavily
- [ ] Connection to information theory — bits needed to encode a message

**Why it matters for transformers:**
The entire training signal for an LLM comes from cross-entropy loss over next-token predictions. Understanding this means you understand *what the model is actually optimising for*.

**References:**
- [ ] 📺 **StatQuest — "Cross Entropy" (YouTube)** — search "StatQuest cross entropy"
- [ ] 📺 **Andrej Karpathy — micrograd** — builds loss and backprop from scratch. https://www.youtube.com/watch?v=VMj-3S1tku0

**You're done when:** You can explain why `-log(0.01)` is a much higher loss than `-log(0.99)` and what that means for training.

---

---

# ERA 1 — The RNN World (2014–2016)
> This era explains *why* transformers were invented. Every problem you see here is something the transformer was designed to fix.

---

## - [ ] Phase 1.1 — Word Embeddings & Vector Space

**Concept:**
- [ ] Words as vectors — "king" - "man" + "woman" ≈ "queen"
- [ ] Why one-hot encoding fails (sparse, no semantic meaning)
- [ ] Embeddings as a lookup table: token ID → dense vector
- [ ] The embedding space: similar words cluster together
- [ ] `nn.Embedding` in PyTorch — just a matrix with a row per token

**Types/Variants:**
- [ ] Word2Vec (2013) — trained by predicting context words (skip-gram) or centre word (CBOW)
- [ ] GloVe — trained on word co-occurrence statistics
- [ ] Learned embeddings in modern transformers — trained end-to-end with the model

**Why it matters:**
Embeddings are the first layer of every transformer. Understanding that they're not just random — they encode semantic relationships — changes how you think about what the model is doing.

**References:**
- [ ] 📺 **3Blue1Brown — "Word2Vec" visual explanation** — search "3Blue1Brown word2vec"
- [ ] 📖 **Jay Alammar — "The Illustrated Word2Vec"** — https://jalammar.github.io/illustrated-word2vec/
- [ ] 📺 **StatQuest — Word Embedding and Word2Vec** — search "StatQuest word2vec"

**You're done when:** You can explain why the vector arithmetic "king - man + woman = queen" works.

---

## - [ ] Phase 1.2 — Recurrent Neural Networks (RNN)

**Concept:**
- [ ] Why feedforward networks fail on sequential data (no memory of past inputs)
- [ ] The RNN hidden state — a running "memory" updated at each time step
- [ ] Unrolling an RNN through time — it's just the same network applied repeatedly
- [ ] How backpropagation through time (BPTT) works
- [ ] The sequential bottleneck — must process token 1 before token 2 before token 3

**The hidden state formula:**
`h_t = tanh(W_h * h_{t-1} + W_x * x_t + b)`

**Implement:**
Build a character-level RNN from scratch in PyTorch that predicts the next character.

**References:**
- [ ] 📺 **Andrej Karpathy — "The Unreasonable Effectiveness of Recurrent Neural Networks"** (blog, must-read) — http://karpathy.github.io/2015/05/21/rnn-effectiveness/
- [ ] 📺 **Andrej Karpathy — makemore series (YouTube)** — builds language models from scratch, starts with bigrams and builds to RNNs. https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ
- [ ] 📺 **StatQuest — RNNs clearly explained** — search "StatQuest RNN"

**You're done when:** You can draw the RNN unrolled through time and explain what the hidden state contains.

---

## - [ ] Phase 1.3 — Vanishing & Exploding Gradients

**Concept:**
- [ ] During BPTT, gradients are multiplied together across every time step
- [ ] If weights < 1: gradients shrink exponentially → early tokens get no learning signal (vanishing)
- [ ] If weights > 1: gradients grow exponentially → training becomes unstable (exploding)
- [ ] This is why RNNs forget information from early in long sequences
- [ ] Gradient clipping — the simple fix for exploding gradients (clips the norm)

**Why it matters:**
This problem is the entire reason LSTM was invented and one of the reasons residual connections are critical in transformers.

**References:**
- [ ] 📺 **StatQuest — "Vanishing and Exploding Gradients"** — search "StatQuest vanishing gradient"
- [ ] 📖 **Distill.pub — "Understanding LSTM Networks"** — https://colah.github.io/posts/2015-08-Understanding-LSTMs/

**You're done when:** You can explain mathematically why multiplying numbers less than 1 together many times approaches zero.

---

## - [ ] Phase 1.4 — LSTM & GRU

**Concept:**
- [ ] LSTM (Long Short-Term Memory) — adds a separate "cell state" that carries information over long distances
- [ ] Three gates: forget gate (what to erase), input gate (what to write), output gate (what to read)
- [ ] The cell state is additive — gradients can flow back through addition without shrinking
- [ ] GRU — simplified LSTM with two gates instead of three, similar performance, less compute

**The key insight:**
The additive update to the cell state is what prevents vanishing gradients. This same idea — adding rather than multiplying — is exactly why residual connections in transformers work.

**References:**
- [ ] 📖 **Chris Olah — "Understanding LSTM Networks"** — the most famous blog post in deep learning. https://colah.github.io/posts/2015-08-Understanding-LSTMs/
- [ ] 📺 **StatQuest — LSTM clearly explained** — search "StatQuest LSTM"
- [ ] 📺 **Andrej Karpathy makemore Part 5** — covers backprop and gating mechanisms

**You're done when:** You can draw all three LSTM gates and explain what each one does to the cell state.

---

## - [ ] Phase 1.5 — RNN Encoder-Decoder (Seq2Seq, 2014)

**Concept:**
- [ ] Encoder RNN: reads the entire input sequence, updates hidden state at each step
- [ ] The final hidden state = context vector (compressed summary of everything)
- [ ] Decoder RNN: takes the context vector as its initial hidden state, generates output one token at a time
- [ ] At each decoder step: previous output token + context vector → next token

**Teacher Forcing:**
- [ ] During training, we feed the correct previous token to the decoder at each step (not the predicted one)
- [ ] This makes training stable and fast
- [ ] During inference, we feed the model's own predictions — this gap is called "exposure bias"
- [ ] Important to understand: training and inference behaviour differ because of this

**The Bottleneck Problem:**
- [ ] The entire input (however long) is compressed into one fixed-size vector
- [ ] For long sentences, this vector loses information about early tokens
- [ ] Translation quality drops sharply for long sequences
- [ ] This is the core motivation for Bahdanau attention

**Implement:**
Build a seq2seq model that reverses a sequence (e.g. [1,2,3,4,5] → [5,4,3,2,1]). Feel the bottleneck.

**References:**
- [ ] 📄 **Original paper: "Sequence to Sequence Learning with Neural Networks" (Sutskever 2014)** — https://arxiv.org/abs/1409.3215
- [ ] 📺 **Seq2seq tutorial — search "PyTorch seq2seq tutorial" on pytorch.org**
- [ ] 📖 **Jay Alammar — "Visualising a neural machine translation model"** — https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/

**You're done when:** You feel frustrated by the bottleneck problem. That frustration is what motivated Bahdanau.

---

## - [ ] Phase 1.6 — Bahdanau Attention (2015)

**Concept:**
- [ ] Instead of one context vector, encoder keeps ALL hidden states (h1, h2, ..., hN)
- [ ] At each decoder step, compute an alignment score between the decoder's current state and every encoder hidden state
- [ ] Convert alignment scores to weights via softmax
- [ ] Take a weighted sum of all encoder hidden states = dynamic context vector (changes every step)
- [ ] The decoder "looks back" at the relevant parts of the input at each generation step

**The alignment matrix:**
- [ ] Rows = decoder steps (output positions)
- [ ] Columns = encoder steps (input positions)
- [ ] Each cell = how much attention the decoder pays to that input token when generating that output token
- [ ] Visualising this matrix is one of the most beautiful things in NLP — you can literally see the model aligning "cat" → "chat" in French translation

**Key terms:**
- [ ] Soft attention = weighted average over all positions (differentiable, can be trained)
- [ ] Hard attention = pick one position (not differentiable, requires RL to train) — not covered here
- [ ] This cross-attention idea (query from decoder, keys/values from encoder) is the same concept that appears in the 2017 transformer

**References:**
- [ ] 📄 **Original paper: "Neural Machine Translation by Jointly Learning to Align and Translate" (Bahdanau 2015)** — https://arxiv.org/abs/1409.0473
- [ ] 📖 **Jay Alammar — "Visualising neural machine translation"** — https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/ (same link as above, covers attention section)
- [ ] 📺 **Computerphile — "Attention in Neural Networks"** — search "Computerphile attention neural networks"

**You're done when:** You can draw the attention weight matrix for a translation example and explain what each cell represents.

---

## - [ ] Phase 1.7 — Why RNN + Attention Still Wasn't Enough

**The remaining problems:**
1. Still sequential — encoder must process word 1 before word 2. Cannot parallelise. Slow to train on large data.
2. The encoder's own hidden states still suffer from the vanishing gradient problem for very long sequences
3. Attention between encoder and decoder (cross-attention) helps the decoder, but the encoder itself still can't attend to itself
4. The number of sequential operations grows linearly with sequence length

**The key question that led to transformers:**
> "What if we apply attention within the encoder itself, so every token can directly attend to every other token? And remove the RNN entirely?"

This is the core insight of the 2017 paper. By the end of this phase, you should feel like you independently arrived at this question.

**References:**
- [ ] 📖 **"Attention is All You Need" paper introduction** — read just the first 2 pages. https://arxiv.org/abs/1706.03762

---

---

# ERA 2 — Transformer Foundations (2017)
> Everything from here comes from "Attention is All You Need." Learn each component, then assemble them.

---

## - [ ] Phase 2.1 — Tokenization

**Concept:**
- [ ] Why we can't feed raw text — models need discrete integer inputs
- [ ] Character-level tokenization — simple but vocabulary is tiny, sequences are long
- [ ] Word-level tokenization — vocabulary explodes, can't handle unknown words
- [ ] Byte Pair Encoding (BPE) — starts with characters, merges frequent pairs iteratively
- [ ] Subword tokenization balances vocabulary size and sequence length
- [ ] Special tokens: `<|endoftext|>`, `[CLS]`, `[SEP]`, `[PAD]`

**Types/Variants:**
- [ ] BPE (GPT family) — merge-based
- [ ] WordPiece (BERT) — similar to BPE but picks merges differently
- [ ] SentencePiece (T5, LLaMA) — language-agnostic, works on raw bytes
- [ ] `tiktoken` (OpenAI's library, used in the repo) — fast BPE implementation

**Code in repo:**
- [ ] `tiktoken.get_encoding('r50k_base')` in `data_preprocess.py`
- [ ] Vocabulary size = 50304 in `config.py`

**References:**
- [ ] 📺 **Andrej Karpathy — "Let's build the GPT tokenizer" (YouTube)** — builds BPE from scratch. https://www.youtube.com/watch?v=zduSFxRajkE
- [ ] 📖 **HuggingFace — "Summary of the Tokenizers"** — https://huggingface.co/docs/transformers/tokenizer_summary

**You're done when:** You can explain why "unhappiness" might become ["un", "happiness"] and why that's better than one token or three characters.

---

## - [ ] Phase 2.2 — Token Embeddings

**Concept:**
- [ ] Token ID (integer) → dense vector via a lookup table (`nn.Embedding`)
- [ ] The embedding matrix has shape `[vocab_size, n_embed]`
- [ ] Each row is the vector representation of one token
- [ ] These are learned during training — they start random and gradually encode semantic meaning
- [ ] The embedding dimension (`n_embed`) is a key hyperparameter — larger = more capacity

**Code in repo:**
- [ ] `self.token_embed = nn.Embedding(vocab_size, n_embed)` in `transformer.py`
- [ ] `n_embed = 2048` for the billion-parameter model

**References:**
- [ ] 📺 **StatQuest — "Word Embedding and Word2Vec"** — search YouTube
- [ ] 📖 **PyTorch nn.Embedding docs** — https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html

---

## - [ ] Phase 2.3 — Positional Encoding

**Concept:**
- [ ] Unlike RNNs, transformers process all tokens simultaneously — no inherent order
- [ ] The same token in position 1 vs position 10 would be identical without positional encoding
- [ ] Solution: add a position-dependent vector to each token embedding
- [ ] Token embedding + position embedding = input to the transformer

**Types/Variants:**
- [ ] Sinusoidal (original 2017 paper) — fixed mathematical formula using sin/cos at different frequencies. Not learned. Generalises to longer sequences than seen in training.
- [ ] Learned positional embeddings (the repo) — `nn.Embedding(context_length, n_embed)`. Simple, works well for fixed context lengths.
- [ ] RoPE (Rotary Position Embedding, LLaMA) — encodes relative positions by rotating embedding vectors. Better for long contexts. Learn after the repo.
- [ ] ALiBi — adds a bias to attention scores based on distance. Learn after the repo.

**Code in repo:**
- [ ] `self.position_embed = nn.Embedding(context_length, n_embed)` in `transformer.py`
- [ ] `_pre_attn_pass()` — where `token_embedding + position_embedding` happens

**References:**
- [ ] 📖 **Jay Alammar — "The Illustrated Transformer"** — positional encoding section. https://jalammar.github.io/illustrated-transformer/
- [ ] 📄 **Original paper section 3.5** — https://arxiv.org/abs/1706.03762

**You're done when:** You can explain why adding (not concatenating) position embeddings to token embeddings is a valid design choice.

---

## - [ ] Phase 2.4 — General Attention Mechanism

> This is the most important phase in the entire plan. Take your time.

**Concept:**
- [ ] The database analogy: a Query asks a question, Keys are labels on stored information, Values are the actual stored information
- [ ] Step 1: Compute similarity score between Query and each Key → dot product
- [ ] Step 2: Scale by `1/sqrt(d_k)` to prevent softmax saturation in high dimensions
- [ ] Step 3: Apply softmax → attention weights (sum to 1)
- [ ] Step 4: Take weighted sum of Values → output

**The formula:**
```
Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d_k)) @ V
```

**Why scale by sqrt(d_k)?**
In high dimensions, dot products grow large in magnitude. Large inputs to softmax → near-zero gradients → no learning. Scaling keeps dot products in a reasonable range.

**Connection to Bahdanau:**
Bahdanau used a small neural network to compute alignment scores. The transformer simplifies this to a dot product — cleaner, faster, and parallelisable.

**References:**
- [ ] 📖 **Jay Alammar — "The Illustrated Transformer"** — read just the attention section first. https://jalammar.github.io/illustrated-transformer/
- [ ] 📺 **3Blue1Brown — "Attention in transformers" (YouTube)** — the best visual explanation of attention ever made. https://www.youtube.com/watch?v=eMlx5fFNoYc
- [ ] 📄 **"Attention is All You Need" section 3.2** — https://arxiv.org/abs/1706.03762

**You're done when:** You can derive the attention formula from scratch on paper without looking it up.

---

## - [ ] Phase 2.5 — Self-Attention

**Concept:**
- [ ] In general attention, Q, K, V can come from different sequences
- [ ] In self-attention, Q, K, V all come from the **same** sequence
- [ ] Each token creates its own Q, K, V vectors via learned linear projections:
  - `Q = X @ W_Q`, `K = X @ W_K`, `V = X @ W_V`
- [ ] Each token attends to every other token in its own sequence
- [ ] Result: each token's output is a weighted combination of all tokens' values, weighted by relevance

**Example:**
In "The animal didn't cross the street because it was too tired" — self-attention helps "it" attend strongly to "animal", learning the coreference relationship.

**Two types:**
1. **Bidirectional self-attention** — each token sees all others. Used in encoders (BERT). Rich contextual understanding but can't generate text.
2. **Masked (Causal) self-attention** — each token sees only past tokens. Used in decoders (GPT, the repo). Enables autoregressive text generation.

**The causal mask:**
- [ ] A lower-triangular matrix of 1s and 0s
- [ ] Before softmax: fill masked positions with `-inf`
- [ ] After softmax: `-inf` → 0 (those positions get zero attention weight)
- [ ] This prevents the model from "cheating" by looking at future tokens

**Code in repo:**
- [ ] `class Head` in `attention.py` — full single-head self-attention
- [ ] `self.tril` — the causal mask (lower triangular matrix)
- [ ] `masked_fill(self.tril[:T,:T] == 0, float('-inf'))` — applying the mask

**References:**
- [ ] 📺 **Andrej Karpathy — "Let's build GPT from scratch" (YouTube)** — builds self-attention from scratch step by step. The most important video in this plan. https://www.youtube.com/watch?v=kCc8FmEb1nY
- [ ] 📖 **Jay Alammar — "The Illustrated GPT-2"** — https://jalammar.github.io/illustrated-gpt2/

**You're done when:** You can implement single-head causal self-attention in PyTorch from memory.

---

## - [ ] Phase 2.6 — Multi-Head Attention

**Concept:**
- [ ] Single attention head = one "perspective" on the relationships between tokens
- [ ] Different heads can learn different relationship types simultaneously:
  - One head might track syntactic dependencies
  - Another might track coreference ("it" → "animal")
  - Another might track positional proximity
- [ ] Run `n_head` attention heads in parallel, each with its own W_Q, W_K, W_V matrices
- [ ] Each head gets a smaller dimension: `head_size = n_embed / n_head`
- [ ] Concatenate all head outputs → project back to `n_embed` with a final linear layer

**Why concatenate then project?**
The concatenation gives the model all the information from all heads. The final projection allows the model to mix and reweight that information.

**Code in repo:**
- [ ] `class MultiHeadAttention` in `attention.py`
- [ ] Each head: `Head(n_embed // n_head, n_embed, context_length)`
- [ ] `torch.cat([h(x) for h in self.heads], dim=-1)` — concatenation
- [ ] `self.proj = nn.Linear(n_embed, n_embed)` — final projection

**References:**
- [ ] 📺 **Andrej Karpathy — "Let's build GPT" (same video)** — covers multi-head attention
- [ ] 📖 **"Attention is All You Need" section 3.2.2** — https://arxiv.org/abs/1706.03762
- [ ] 📖 **Jay Alammar — "The Illustrated Transformer" (multi-head section)** — https://jalammar.github.io/illustrated-transformer/

**You're done when:** You can explain why 8 heads of size 64 is equivalent in compute to 1 head of size 512 but more expressive.

---

## - [ ] Phase 2.7 — Cross-Attention

**Concept:**
- [ ] Like self-attention, but Q comes from one sequence and K, V come from a different sequence
- [ ] `Q = decoder_state @ W_Q`
- [ ] `K = encoder_output @ W_K`
- [ ] `V = encoder_output @ W_V`
- [ ] The decoder "queries" the encoder's memory at each generation step
- [ ] This is the transformer version of Bahdanau attention — same idea, cleaner formula

**Where it appears:**
- [ ] Encoder-Decoder models (T5, BART, original transformer)
- [ ] Each decoder block has: masked self-attention → cross-attention → MLP
- [ ] **Not in the repo** (decoder-only model), but essential to understand for the full picture

**Connection back to Era 1:**
Bahdanau: alignment scores from a neural network, applied to RNN hidden states.
Cross-attention: alignment scores from dot product, applied to encoder output vectors.
Same intuition, 3 years apart, completely different implementation.

**References:**
- [ ] 📖 **Jay Alammar — "The Illustrated Transformer"** — encoder-decoder section. https://jalammar.github.io/illustrated-transformer/
- [ ] 📖 **Jay Alammar — "The Illustrated T5"** — https://jalammar.github.io/illustrated-t5/

---

## - [ ] Phase 2.8 — Attention Weight Visualisation

**Concept:**
- [ ] Plot the attention weight matrix for a trained model — rows = query tokens, columns = key tokens
- [ ] Colour intensity = attention weight (how much each token attends to each other token)
- [ ] Different heads learn visibly different patterns — some track syntax, some track position, some track semantics
- [ ] This is one of the most powerful tools for building intuition about what transformers "see"

**References:**
- [ ] 📖 **Jay Alammar — "The Illustrated BERT"** — shows attention patterns from real models. https://jalammar.github.io/illustrated-bert/
- [ ] 🛠 **BertViz tool** — visualise attention in real models. https://github.com/jessevig/bertviz

---

## - [ ] Phase 2.9 — Feed-Forward Network (MLP)

**Concept:**
- [ ] Attention decides which tokens to mix information from. MLP decides what to do with that information.
- [ ] Applied to each token independently (same weights, different inputs — "position-wise")
- [ ] Structure: Linear (n_embed → 4×n_embed) → Activation → Linear (4×n_embed → n_embed)
- [ ] The 4× expansion gives the network more capacity to transform the representation
- [ ] This is where much of the model's "factual knowledge" is stored (research has shown this)

**Activation functions:**
- [ ] ReLU (the repo) — simple, `max(0, x)`. Works well.
- [ ] GELU (GPT-2, BERT) — smoother version of ReLU. Slightly better empirically.
- [ ] SwiGLU (LLaMA, PaLM) — gated activation, better performance. Learn after the repo.

**Code in repo:**
- [ ] `class MLP` in `mlp.py`
- [ ] Hidden layer: `nn.Linear(n_embed, 4 * n_embed)`
- [ ] Projection: `nn.Linear(4 * n_embed, n_embed)`

**References:**
- [ ] 📄 **"Transformer Feed-Forward Layers Are Key-Value Memories" (Geva 2021)** — interesting paper on what MLPs store. https://arxiv.org/abs/2012.14913
- [ ] 📖 **"Attention is All You Need" section 3.3** — https://arxiv.org/abs/1706.03762

**You're done when:** You can explain why removing the non-linearity (activation function) would make the MLP equivalent to a single linear layer.

---

## - [ ] Phase 2.10 — Residual Connections

**Concept:**
- [ ] Instead of `x = sublayer(x)`, we use `x = x + sublayer(x)`
- [ ] The `+x` is the residual connection (also called skip connection)
- [ ] Why? Gradients can flow directly backwards through the `+` operation without passing through the sublayer
- [ ] This is the same additive principle that makes LSTM cells work
- [ ] In a 64-layer transformer, residuals are what make training possible at all
- [ ] They also allow the model to "skip" a layer if it's not useful — the layer just learns to output ~zero

**References:**
- [ ] 📄 **"Deep Residual Learning for Image Recognition" (He 2016)** — the paper that introduced residuals. https://arxiv.org/abs/1512.03385
- [ ] 📺 **3Blue1Brown — discusses residuals in transformer video** — https://www.youtube.com/watch?v=eMlx5fFNoYc

---

## - [ ] Phase 2.11 — Layer Normalisation

**Concept:**
- [ ] Normalises activations across the embedding dimension (not across the batch)
- [ ] Keeps activations in a reasonable range throughout training — prevents them from exploding or vanishing
- [ ] Formula: `(x - mean(x)) / std(x) * gamma + beta` where gamma, beta are learned
- [ ] BatchNorm (common in CNNs) normalises across the batch — doesn't work well for variable-length sequences

**Pre-LN vs Post-LN:**
- [ ] Original 2017 paper: Post-LN (LayerNorm after residual addition) — less stable for deep models
- [ ] Modern practice (the repo): Pre-LN (LayerNorm before sublayer) — more stable, easier to train deep networks
- [ ] `x = x + attn(LayerNorm(x))` ← Pre-LN pattern (the repo)

**Code in repo:**
- [ ] `self.ln1 = nn.LayerNorm(n_embed)`, `self.ln2 = nn.LayerNorm(n_embed)` in `transformer_block.py`
- [ ] `x = x + self.attn(self.ln1(x))` — Pre-LN with residual

**References:**
- [ ] 📄 **"Layer Normalization" (Ba 2016)** — https://arxiv.org/abs/1607.06450
- [ ] 📺 **StatQuest — "Layer Normalization"** — search YouTube

**You're done when:** You can explain the difference between LayerNorm and BatchNorm and why LayerNorm is preferred in transformers.

---

## - [ ] Phase 2.12 — Dropout

**Concept:**
- [ ] During training, randomly set some activations to zero (with probability p, typically 0.1–0.3)
- [ ] Forces the network to not rely on any single neuron — builds redundancy
- [ ] Effectively trains an ensemble of sub-networks
- [ ] During inference, dropout is turned off (all neurons active)
- [ ] In PyTorch: `nn.Dropout(p=0.1)` and `model.train()` / `model.eval()` toggle it

**Where it appears in transformers:**
- [ ] After attention output
- [ ] After MLP output
- [ ] After embedding layer (sometimes)

**References:**
- [ ] 📄 **"Dropout: A Simple Way to Prevent Neural Networks from Overfitting" (Srivastava 2014)** — https://www.jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf
- [ ] 📺 **StatQuest — "Dropout"** — search YouTube

---

## - [ ] Phase 2.13 — The Transformer Block

**Concept:**
Now assemble everything from 2.4–2.12 into one block:
```
Input x
  → LayerNorm (2.11)
  → Multi-Head Self-Attention (2.6)
  → + residual (2.10)           ← first sub-layer
  → LayerNorm (2.11)
  → Feed-Forward MLP (2.9)
  → + residual (2.10)           ← second sub-layer
Output x
```

Stacking N of these blocks = the transformer's depth. More blocks = more capacity but harder to train (residuals solve this).

**Code in repo:**
- [ ] `class Block` in `transformer_block.py`
- [ ] `N_BLOCKS = 64` for the billion-parameter model, `N_BLOCKS = 1` for the 13M model

**You're done when:** You can draw a single transformer block from memory with every connection labelled correctly.

---

---

# ERA 3 — The Three Architectures
> Same building blocks, assembled differently for different purposes.

---

## - [ ] Phase 3.1 — Encoder-Only (BERT-style)

**Architecture:**
- [ ] Stack of transformer blocks with **bidirectional** self-attention (no causal mask)
- [ ] Every token attends to every other token in both directions
- [ ] Pretrained with Masked Language Modelling (MLM): randomly mask 15% of tokens, predict them
- [ ] Also uses Next Sentence Prediction (NSP) during pretraining

**Why bidirectional?**
Understanding tasks (classification, NER, question answering) benefit from seeing the full context in both directions. "The bank was steep" — knowing the word after "bank" helps disambiguate.

**Can it generate text?** No — because during training it sees all positions, it can't be used autoregressively.

**Used for:** Text classification, Named Entity Recognition, extractive QA, sentence embeddings, search.

**Examples:** BERT, RoBERTa, DistilBERT, ALBERT

**References:**
- [ ] 📖 **Jay Alammar — "The Illustrated BERT"** — https://jalammar.github.io/illustrated-bert/
- [ ] 📄 **BERT paper** — https://arxiv.org/abs/1810.04805

---

## - [ ] Phase 3.2 — Decoder-Only (GPT-style) — The Repo

**Architecture:**
- [ ] Stack of transformer blocks with **masked (causal)** self-attention only
- [ ] Each token can only attend to itself and past tokens
- [ ] Pretrained with next-token prediction: given tokens 1..N, predict token N+1
- [ ] No cross-attention (no encoder to attend to)

**Why causal masking?**
During training, we can compute all positions in parallel (the mask prevents cheating), but during inference, we generate one token at a time — the mask makes these consistent.

**Used for:** Text generation, language modelling, code generation, chat (with SFT).

**Examples:** GPT-1/2/3/4, LLaMA, Mistral, Claude, Gemini, **the repo's model**

**The evolutionary step:**
OpenAI showed in 2018 that a decoder-only model trained on a huge amount of text could be fine-tuned for almost any NLP task — the "language model pretrain → task fine-tune" paradigm.

**References:**
- [ ] 📺 **Andrej Karpathy — "Let's build GPT from scratch"** — https://www.youtube.com/watch?v=kCc8FmEb1nY
- [ ] 📖 **Jay Alammar — "The Illustrated GPT-2"** — https://jalammar.github.io/illustrated-gpt2/
- [ ] 📄 **GPT-1 paper: "Improving Language Understanding by Generative Pre-Training"** — https://openai.com/research/language-unsupervised

---

## - [ ] Phase 3.3 — Encoder-Decoder (Original Transformer)

**Architecture:**
- [ ] **Encoder:** Stack of blocks with bidirectional self-attention. Reads the full input.
- [ ] **Decoder:** Stack of blocks each containing:
  1. Masked self-attention (on generated output so far)
  2. Cross-attention (Q from decoder, K/V from encoder output)
  3. MLP
- [ ] This is the architecture from the 2017 paper, designed for translation

**The cross-attention connection:**
This is the transformer version of Bahdanau attention. The decoder queries the encoder's output at every step, deciding which parts of the input to focus on for each output token.

**Used for:** Machine translation, summarisation, document-to-document tasks.

**Examples:** Original transformer (2017), T5, BART, mT5

**The conceptual arc (full history):**
```
RNN Enc-Dec (2014)              → encoder-decoder structure
+ Bahdanau attention (2015)     → cross-attention concept
+ replace RNN with self-attn    → Transformer Enc-Dec (2017)
+ remove encoder                → Decoder-only GPT (2018)
+ remove decoder                → Encoder-only BERT (2018)
```

**References:**
- [ ] 📄 **"Attention is All You Need" (Vaswani 2017)** — https://arxiv.org/abs/1706.03762
- [ ] 📖 **Jay Alammar — "The Illustrated Transformer"** — https://jalammar.github.io/illustrated-transformer/
- [ ] 📖 **Jay Alammar — "The Illustrated T5"** — https://jalammar.github.io/illustrated-t5/

---

---

# ERA 4 — Full Model + Training
> Assemble the complete system and run it.

---

## - [ ] Phase 4.1 — Full Model Assembly

**Concept:**
- [ ] Token embedding + Position embedding → input to block stack
- [ ] N transformer blocks (each refining the representations)
- [ ] Final LayerNorm
- [ ] Linear head: `n_embed → vocab_size` (unembedding)
- [ ] Logits → softmax → probability distribution over next token
- [ ] During training: compute cross-entropy loss against actual next tokens
- [ ] During inference: sample from the distribution → feed back as next input token

**Shapes to track through the model (13M config):**
```
Input:      [batch, seq_len]                    e.g. [32, 128]
After embed: [batch, seq_len, n_embed]          e.g. [32, 128, 128]
After blocks: [batch, seq_len, n_embed]         e.g. [32, 128, 128]
After LM head: [batch, seq_len, vocab_size]     e.g. [32, 128, 50304]
```

**Code in repo:**
- [ ] `class Transformer` in `transformer.py`
- [ ] `generate()` method — the inference loop

---

## - [ ] Phase 4.2 — Weight Initialisation

**Concept:**
- [ ] All weights start random — but the distribution matters enormously
- [ ] Too large: activations explode in the first forward pass
- [ ] Too small: activations vanish
- [ ] Xavier/Glorot initialisation — scales weights by `1/sqrt(fan_in)` for sigmoid/tanh
- [ ] Kaiming/He initialisation — scales by `sqrt(2/fan_in)` for ReLU layers
- [ ] In transformers: residual projection layers are often initialised with a smaller scale (e.g. `1/sqrt(N_BLOCKS)`) so the residuals start near-zero

**Why it matters:**
Poor initialisation can make a model untrainable regardless of all other hyperparameters. GPT-2 introduced a specific initialisation scheme for deep transformer residuals.

**References:**
- [ ] 📺 **Andrej Karpathy — "Building makemore Part 3: Activations & Gradients"** — covers initialisation deeply. https://www.youtube.com/watch?v=P6sfmUTpUmc

---

## - [ ] Phase 4.3 — AdamW Optimiser

**Concept:**
- [ ] Adam = Adaptive Moment Estimation — maintains a running average of gradients and squared gradients for each parameter
- [ ] Adapts the learning rate per parameter — parameters with small gradients get larger effective LR and vice versa
- [ ] AdamW = Adam + decoupled weight decay (L2 regularisation applied directly to weights, not through gradient)
- [ ] Why not SGD? SGD with transformers requires very careful LR tuning and converges much slower

**Hyperparameters:**
- [ ] `lr` — peak learning rate (typically 1e-4 to 3e-4 for transformers)
- [ ] `betas = (0.9, 0.95)` — momentum terms (standard for LLMs)
- [ ] `weight_decay = 0.1` — regularisation strength

**Code in repo:**
- [ ] `torch.optim.AdamW(model.parameters(), lr=config['t_lr'])` in `train_transformer.py`

**References:**
- [ ] 📺 **StatQuest — "Adam Optimizer"** — search YouTube
- [ ] 📄 **"Decoupled Weight Decay Regularization" (AdamW paper)** — https://arxiv.org/abs/1711.05101

---

## - [ ] Phase 4.4 — Learning Rate Schedule & Gradient Clipping

**Learning rate schedule:**
- [ ] Warmup: start with very small LR, ramp up to peak LR over the first few thousand steps
  - Why? At the start, weights are random — large LR causes chaos
- [ ] Decay: after warmup, decay LR (cosine or step decay)
  - Why? Once the model has found a good region, smaller steps find the precise minimum
- [ ] The repo uses step decay: fixed LR for 50k steps, then drops to 1/10th

**Gradient clipping:**
- [ ] If the gradient norm exceeds a threshold (typically 1.0), rescale the entire gradient
- [ ] Prevents exploding gradients in early training
- [ ] `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` in the repo

**Code in repo:**
- [ ] `clip_grad_norm_` in `train_transformer.py`
- [ ] LR decay at step `T_LR_DECAY_STEP = 50000`

---

## - [ ] Phase 4.5 — Text Generation Strategies

**Concept:**
- [ ] After the forward pass, we have logits (unnormalised scores) for every token in the vocabulary
- [ ] Apply softmax → probability distribution
- [ ] How do we pick the next token?

**Strategies:**
- [ ] **Greedy decoding** — always pick the highest probability token. Fast but repetitive.
- [ ] **Temperature sampling** — divide logits by temperature T before softmax. T<1 makes it more confident (less random), T>1 makes it more random.
- [ ] **Top-k sampling** — only sample from the top k most likely tokens. Prevents very unlikely tokens.
- [ ] **Top-p (nucleus) sampling** — sample from the smallest set of tokens whose cumulative probability exceeds p.
- [ ] **Beam search** — keep the top B candidate sequences at each step. Better for translation, worse for creative text.

**Code in repo:**
- [ ] `generate()` in `transformer.py` — uses multinomial sampling with softmax

**References:**
- [ ] 📖 **HuggingFace — "How to generate text"** — https://huggingface.co/blog/how-to-generate

---

## - [ ] Phase 4.6 — Run the 13M Model

This is the milestone of Era 4. Train the 13M parameter model from the repo. Then experiment:

1. Change `N_HEAD` — watch how attention quality changes
2. Remove the causal mask — observe what happens to generation
3. Change MLP expansion from 4x to 2x — does loss change?
4. Increase `N_BLOCKS` — does it get better or overfit?
5. Try different learning rates — see how loss curves respond
6. Visualise attention weights for a trained model

Breaking things on purpose is how you truly internalise the concepts.

---

---

# ERA 5 — Modern LLM Improvements
> Learn these after you've trained the repo model. These are what separate GPT-2 (2019) from LLaMA-3 (2024).

---

## - [ ] Phase 5.1 — Better Positional Encodings

**RoPE (Rotary Position Embedding):**
- [ ] Used in: LLaMA, Mistral, Gemma, Qwen
- [ ] Encodes relative position by rotating query and key vectors
- [ ] Advantage: naturally generalises to longer contexts than seen in training
- [ ] The rotation angle depends on the distance between tokens, not their absolute position

**ALiBi (Attention with Linear Biases):**
- [ ] Used in: BLOOM, MPT
- [ ] Adds a linear bias to attention scores based on token distance (closer tokens get higher scores)
- [ ] No positional embedding added to token embeddings at all

**References:**
- [ ] 📄 **RoPE paper: "RoFormer"** — https://arxiv.org/abs/2104.09864
- [ ] 📄 **ALiBi paper** — https://arxiv.org/abs/2108.12409

---

## - [ ] Phase 5.2 — Efficient Attention Variants

**Grouped-Query Attention (GQA):**
- [ ] Used in: LLaMA-2, Mistral
- [ ] Multiple query heads share the same key and value heads
- [ ] Reduces memory during inference — KV cache is much smaller
- [ ] Almost no quality loss

**Multi-Query Attention (MQA):**
- [ ] Extreme case: all query heads share one key head and one value head
- [ ] Even smaller KV cache, slight quality loss

**Flash Attention:**
- [ ] Not a different attention formula — it computes the same result but more efficiently
- [ ] Uses tiled computation to avoid materialising the full attention matrix in memory
- [ ] Up to 3-4× faster than standard attention, crucial for long sequences
- [ ] https://github.com/Dao-AILab/flash-attention

**References:**
- [ ] 📄 **GQA paper** — https://arxiv.org/abs/2305.13245
- [ ] 📄 **FlashAttention paper** — https://arxiv.org/abs/2205.14135

---

## - [ ] Phase 5.3 — Better Activation & Normalisation

**SwiGLU (used in LLaMA, PaLM):**
- [ ] Replaces ReLU in the MLP: `SwiGLU(x) = Swish(xW) ⊗ (xV)`
- [ ] Gated — one branch gates another. Consistently outperforms ReLU and GELU.
- [ ] Uses 3 linear layers instead of 2, with 2/3 of the hidden dim to keep parameter count similar.

**RMSNorm (used in LLaMA, T5):**
- [ ] Simplified version of LayerNorm — only normalises by RMS (no mean subtraction)
- [ ] Slightly faster. Works as well or better than LayerNorm in practice.

**References:**
- [ ] 📄 **LLaMA paper** — https://arxiv.org/abs/2302.13971

---

## - [ ] Phase 5.4 — KV Cache

**Concept:**
- [ ] During autoregressive generation, at each step the model processes the full sequence so far
- [ ] But the Key and Value vectors for past tokens don't change — why recompute them?
- [ ] KV cache: store K and V from previous steps, only compute K and V for the new token
- [ ] Memory cost: grows linearly with sequence length
- [ ] Speed benefit: inference is O(n) per step instead of O(n²)

This is why long-context models require a lot of GPU memory during inference.

**References:**
- [ ] 📺 **Search "KV cache explained" on YouTube** — several good 10-minute explainers

---

## - [ ] Phase 5.5 — Scaling Laws

**Concept:**
- [ ] Kaplan et al. (OpenAI, 2020) showed model performance (loss) follows predictable power laws as you scale parameters, data, and compute
- [ ] The "Chinchilla" paper (Hoffmann 2022) found that most models were undertrained — you should train a smaller model on more data rather than a huge model on little data
- [ ] Optimal: roughly 20 tokens of training data per parameter
- [ ] These laws tell you, before training, roughly what loss you'll achieve

**References:**
- [ ] 📄 **Scaling Laws paper (Kaplan 2020)** — https://arxiv.org/abs/2001.08361
- [ ] 📄 **Chinchilla paper (Hoffmann 2022)** — https://arxiv.org/abs/2203.15556

---

---

# ERA 6 — Post-Training & Alignment
> Learn these after completing Era 5. The repo has full implementations.

---

## - [ ] Phase 6.1 — Supervised Fine-Tuning (SFT)

**Concept:**
- [ ] Base model: predicts next token. Can't follow instructions.
- [ ] SFT: fine-tune on (instruction, response) pairs → model learns to follow instructions
- [ ] Uses the same cross-entropy loss as pretraining, just on curated instruction data
- [ ] Datasets: Alpaca, Dolly, OpenHermes, ShareGPT

**Code in repo:**
- [ ] `src/post_training/` — SFT implementation
- [ ] `configs/sft.json` — SFT configuration

---

## - [ ] Phase 6.2 — Reward Model

**Concept:**
- [ ] Humans rank two model responses for the same prompt (A vs B)
- [ ] A reward model is trained to predict which response a human would prefer (Bradley-Terry model)
- [ ] Outputs a scalar score for any (prompt, response) pair
- [ ] This score becomes the training signal for RLHF

---

## - [ ] Phase 6.3 — PPO, DPO, GRPO

**PPO (Proximal Policy Optimisation):**
- [ ] Classic RLHF: use the reward model's score to update the policy (the language model)
- [ ] Constrained update (the "proximal" part) — don't change the model too much per step
- [ ] Includes a KL penalty to prevent the model from drifting too far from the SFT model

**DPO (Direct Preference Optimisation):**
- [ ] Skips the reward model entirely
- [ ] Directly fine-tune on preference pairs (chosen vs rejected responses)
- [ ] Simpler, more stable than PPO, comparable performance

**GRPO (Group Relative Policy Optimisation):**
- [ ] Used in DeepSeek-R1 for reasoning
- [ ] Uses verifiable rewards (math answers, code correctness)
- [ ] Group-relative — compares a batch of responses against each other rather than against a reward model

**Code in repo:**
- [ ] `src/post_training/` — all three implemented from scratch in pure PyTorch
- [ ] `POST_TRAINING.md` — full guide

---

---

# Full Resource Reference List

## Core Resources (Must-Read/Watch)

| Resource | Type | Link | Covers |
|---|---|---|---|
| Andrej Karpathy — "Let's build GPT from scratch" | YouTube | https://www.youtube.com/watch?v=kCc8FmEb1nY | Self-attention, transformer block, GPT |
| Andrej Karpathy — makemore series | YouTube playlist | https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ | Bigrams → MLP → RNN → transformer |
| Andrej Karpathy — micrograd | YouTube | https://www.youtube.com/watch?v=VMj-3S1tku0 | Backprop, loss from scratch |
| Jay Alammar — The Illustrated Transformer | Blog | https://jalammar.github.io/illustrated-transformer/ | Full transformer, enc-dec, attention |
| Jay Alammar — Visualising seq2seq with attention | Blog | https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/ | Seq2seq, Bahdanau attention |
| Jay Alammar — The Illustrated BERT | Blog | https://jalammar.github.io/illustrated-bert/ | Encoder-only, BERT pretraining |
| Jay Alammar — The Illustrated GPT-2 | Blog | https://jalammar.github.io/illustrated-gpt2/ | Decoder-only, generation |
| 3Blue1Brown — Attention in Transformers | YouTube | https://www.youtube.com/watch?v=eMlx5fFNoYc | Best visual attention explanation |
| 3Blue1Brown — Essence of Linear Algebra | YouTube playlist | https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab | Vectors, matrices, dot product |
| Chris Olah — Understanding LSTMs | Blog | https://colah.github.io/posts/2015-08-Understanding-LSTMs/ | LSTM gates, vanishing gradient |

## Papers (In Order of Relevance)

| Paper | Year | Link | Why Read It |
|---|---|---|---|
| Attention is All You Need | 2017 | https://arxiv.org/abs/1706.03762 | The transformer paper |
| Neural Machine Translation by Jointly Learning to Align | 2015 | https://arxiv.org/abs/1409.0473 | Bahdanau attention |
| Sequence to Sequence Learning with Neural Networks | 2014 | https://arxiv.org/abs/1409.3215 | Original seq2seq |
| BERT | 2018 | https://arxiv.org/abs/1810.04805 | Encoder-only transformer |
| Deep Residual Learning | 2016 | https://arxiv.org/abs/1512.03385 | Why residuals work |
| Scaling Laws | 2020 | https://arxiv.org/abs/2001.08361 | How to scale models |
| Chinchilla | 2022 | https://arxiv.org/abs/2203.15556 | Optimal training compute |
| LLaMA | 2023 | https://arxiv.org/abs/2302.13971 | Modern LLM architecture |
| FlashAttention | 2022 | https://arxiv.org/abs/2205.14135 | Efficient attention |

## Books

| Book | Link | Best For |
|---|---|---|
| Sebastian Raschka — "Build an LLM from Scratch" | https://github.com/rasbt/LLMs-from-scratch | Concept-first LLM book, very beginner-friendly |
| Dive Into Deep Learning (d2l.ai) | https://d2l.ai | Full DL textbook, free online, has RNN and transformer chapters |

## Tools

| Tool | Link | Use |
|---|---|---|
| The Repo | https://github.com/FareedKhan-dev/train-llm-from-scratch | Your main codebase |
| BertViz | https://github.com/jessevig/bertviz | Visualise attention weights |
| HuggingFace Transformers | https://github.com/huggingface/transformers | Read production transformer code |
| minGPT (Karpathy) | https://github.com/karpathy/minGPT | Clean minimal GPT implementation |
| nanoGPT (Karpathy) | https://github.com/karpathy/nanoGPT | Trainable GPT, similar to the repo |

---

# Timeline

| Era | Content | Time |
|---|---|---|
| 0 | Math foundations | 3–4 days |
| 1 | RNN world (RNN, LSTM, seq2seq, Bahdanau) | 3–4 weeks |
| 2 | Transformer foundations (all components) | 3–4 weeks |
| 3 | Three architectures | 1 week |
| 4 | Full model + training + run the repo | 2 weeks |
| 5 | Modern improvements | 2 weeks |
| 6 | Post-training & alignment | ongoing |
| **Total** | | **~12–14 weeks** |

---

# The One Rule

> **Don't move to the next phase until the current one feels boring.**

When attention feels like magic → you're not ready to move on.
When attention feels obvious → you're ready.

Start here: **https://www.youtube.com/watch?v=VMj-3S1tku0** (Karpathy micrograd — builds intuition for loss and backprop that everything else depends on.)
