# kvetch design

kvetch loads a Llama-style model from a GGUF file and generates text with it.
The name is a placeholder: it means "to complain", and it starts with KV. To
change it, replace `kvetch` across the repo, and rename `cmd/kvetch`.

## Goals

1. Understand every step between a prompt and the next token by writing it.
2. Match llama.cpp's output exactly under greedy sampling.
3. Run a small model in a blog page through WASM.

**Out of scope:** GPUs, training, chat templates, batching, other architectures,
and tokenizers other than Llama's SentencePiece one.

## What is written and what is yours

| Part | Where | State |
|---|---|---|
| GGUF parser, with fuzz test | `internal/gguf` | done |
| Config and weight loading | `internal/model/load.go` | done |
| Generation loop | `internal/engine` | done |
| Command line | `cmd/kvetch` | done |
| Browser worker and page | `cmd/wasm`, `web` | done |
| Tokenizer | `internal/tokenizer` | done, milestone 1 |
| Maths | `internal/nn/ops.go` | done, milestone 2 |
| Forward pass | `internal/model/forward.go` | done, milestones 3 and 4 |
| KV cache | `internal/model/cache.go` | done, milestone 4 |
| Sampling | `internal/sample` | done, milestone 5 |
| Q8_0 weights | `internal/nn/matrix.go` | done, milestone 6 |

Every part is now written. `make progress` lists the tests. To write a part
yourself, replace its body with a `todo.Stub` call, and its tests are skipped
until you delete that line.

## How a token is made

    prompt -> tokenizer -> ids -> Session.Step, once per id -> logits
                                        ^                        |
                                        |                     sampler
                                        +------ next id <--------+--> Bytes -> screen

## Models

| File | Size | Shape | Use |
|---|---|---|---|
| `testdata/tiny-f32.gguf` | 0.4 MB | dim 64, 2 layers, 4 heads, 2 KV heads | tests; random weights, so it prints gibberish |
| `stories260K.gguf` | 1.2 MB | dim 64, 5 layers, 8 heads, 4 KV heads | first real output, and the blog |
| `stories15M-q8_0.gguf` | 26.7 MB | dim 288, 6 layers, 6 heads, 6 KV heads | better stories, milestone 6 |

`make model` and `make model-15m` download the last two from `ggml-org/models`
on Hugging Face. They were trained on TinyStories for karpathy/llama2.c, so they
only continue children's stories. They don't answer questions.

The 260K model was trained on sequences of up to 512 tokens. Its GGUF file may
state a longer context, but the text will fall apart past 512.

## Milestones

### 1. Tokenizer

The full rules are in the comment on `Encode`. Start with the O(n²) version that
rescans every pair after each merge. Prompts are short.

- Ties matter. In `lll`, both pairs score the same, and the leftmost one merges.
- `Bytes` returns bytes because 🐹 arrives as four separate tokens. Turning each
  one into a string would print four broken characters.

Done when: `go test ./internal/tokenizer`

### 2. Maths

Six small functions, each with a formula in its comment.

- **Softmax:** `exp(1000)` is infinity. Subtract the largest input first. This
  doesn't change the answer.
- **RoPE:** GGUF files with the `llama` architecture rotate neighbouring pairs,
  `(x0,x1), (x2,x3)`. Hugging Face code pairs `x[i]` with `x[i+d/2]` and stores
  the weights in a different order. Copying its formula gives wrong output here.

Done when: `go test ./internal/nn -run M2`

### 3. Forward pass, no cache

With `d = HeadDim`, and `*` between vectors meaning element by element:

    x = Embed[token]
    for each layer:
        h = RMSNorm(x, AttnNorm)
        q, k, v = Q·h, K·h, V·h           split into heads of d values
        RoPE(q, pos)  RoPE(k, pos)        each head separately; v is not rotated
        for each query head i:
            g = i / KVGroup               the KV head that it shares
            a[j] = q_i·k_g[j] / sqrt(d)   for j = 0..pos, never later positions
            a = Softmax(a)
            o_i = sum over j of a[j] * v_g[j]
        x = x + AttnOut·(all o_i joined)
        h = RMSNorm(x, FFNNorm)
        x = x + Down·(SiLU(Gate·h) * (Up·h))
    logits = Output·RMSNorm(x, OutNorm)

Call `trace` as you go. `TestM3_Trace` then names the first wrong value, such as
`l0.q_rope pos 3`, so you never have to debug from bad logits.

If position 0 is right and later ones are wrong, suspect RoPE or the attention
loop: at position 0 the rotation is zero and there is only one thing to attend to.

Done when: `go test ./internal/model -run M3`

### 4. KV cache

Forward recomputes every position for every new token. But past keys and values
never change, because no position looks at later ones. Store them, and `Step`
only computes the new position.

- Store keys after RoPE. Each was rotated by its own position, which is fixed.
- The cache holds `2 * Layers * maxSeq * KVHeads * HeadDim` floats. Sharing KV
  heads is what shrinks it.
- Attention reads one layer and one head over all positions. Lay memory out so
  that loop walks straight through it.
- A bug in `Step` that adds the same offset to every position passes the tests, because
  RoPE attention depends only on the distance between positions. Try it.

Done when: `go test ./internal/model -run M4`, which includes matching llama.cpp
for 24 greedy tokens.

### 5. Sampling

After this, `make model run` prints a story.

Temperature, then top-k, then top-p. Filtering leaves probabilities that no
longer add up to 1, so `TopP` and `Pick` work relative to the total. Rounding can
leave `Pick` at the end of the list with nothing chosen. Return the last one.

Done when: `go test ./internal/sample ./internal/engine`

### 6. Q8_0 weights

The block format is described on the `Q8` type. Add up `q[j]*x[j]` within a
block and multiply by the scale once at the end.

Q8_0 logits won't match llama.cpp's closely. It also rounds `x` to 8 bits so that
it can use integer instructions, and kvetch doesn't. On the test model that
moves logits by up to 0.47. The test therefore compares with exact arithmetic on
the Q8_0 weights.

Done when: `go test ./... -run M6`, and `stories15M-q8_0.gguf` runs.

### 7. Speed

All four steps below are done. On an i7-13650HX under Windows, stories15M-q8_0
went from 12 to about 65 tok/s, or 28 on one core. Try new values of `minWork`
on a real model: timing one matrix alone gives a misleading answer.

Profile first: `go test ./internal/model -run '^$' -bench . -cpuprofile cpu.out`.
Nearly all the time should be in `MulVec`. Measure after each change.

1. Stop allocating in `Step`. Keep scratch buffers on `Session`.
2. Unroll `Dot` by 4 or 8 with separate sums, and remove bounds checks.
3. Split the rows of `MulVec` across goroutines. This doesn't help in WASM,
   where Go runs on one thread. It also hurts small matrices.
4. Skip `Output·x` for prompt tokens other than the last. This is `Session.Feed`.

For comparison, the unoptimised loops on two ARM cloud cores, using one thread and a
random model the size of stories15M:

| | Native | WASM in Chrome |
|---|---|---|
| F32 | 99 tok/s | 18 tok/s |
| Q8_0 | 87 tok/s | 14 tok/s |

Q8_0 is slower here. Its gain is the download, 27 MB instead of 98 MB, until the
inner loop uses SIMD.

### 8. Blog

`make web` writes `kvetch.wasm`, `wasm_exec.js` and `model.gguf` next to
`web/index.html` and `web/worker.js`. The blog has its own page for it, at
`/tools/kvetch/`, in the site's design. After a change here, copy every file but
`index.html` into the blog's `public/kvetch/`. The WASM file is 2.9 MB.

- `wasm_exec.js` must come from the Go version that built the WASM file.
- Generation runs in a Web Worker. On the main thread it would freeze the page.
- The original models, `karpathy/tinyllamas` on Hugging Face, are MIT licensed.
  Both pages credit stories260K. Change that if you publish another model.

A good addition is a view of the top 5 candidates at each step, or of attention
weights. `Trace` already has the hook for it.

## Trust

A GGUF file is untrusted input. The parser checks each length against the bytes
that are left before allocating, and the loader checks every tensor's shape.
`make fuzz` covers the parser. Keep both checks if you change those files.

## Tests

Expected values come from llama.cpp through `tools/gen_fixtures.py`. The
intermediate values come from a numpy forward pass in the same script, whose
logits match llama.cpp's to within 0.00001.

**Spoiler:** `numpy_forward` in that script is a full answer to milestone 3.
