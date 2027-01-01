#!/usr/bin/env python3
"""Regenerate testdata/. You only need this if you want to change the fixtures.

    pip install numpy gguf sentencepiece llama-cpp-python
    python3 tools/gen_fixtures.py

It builds a tiny Llama-shaped model with RANDOM weights (so its output is
gibberish on purpose), then records what the correct answers are:

  * token ids, logits and greedy output come from llama.cpp
  * intermediate values (testdata/trace.json) come from the numpy forward pass
    below, which is only trusted because its logits match llama.cpp's

numpy_forward() is a full solution to milestone 3. Don't read it before you
have written your own.
"""
import io, json, os
import numpy as np
import gguf, sentencepiece as spm, llama_cpp

OUT = os.path.join(os.path.dirname(__file__), "..", "testdata")
F32, Q8 = os.path.join(OUT, "tiny-f32.gguf"), os.path.join(OUT, "tiny-q8_0.gguf")
# Every size differs where it can, so a swapped dimension fails loudly.
VOCAB, DIM, LAYERS, HEADS, KV_HEADS, FF, CTX = 384, 64, 2, 4, 2, 96, 64
HEAD_DIM = DIM // HEADS
EPS, BASE = 1e-5, 10000.0

CORPUS = """Once upon a time there was a little gopher named Pip who lived under a big tree.
Pip liked to count acorns and tell stories to the other animals in the forest.
One day the little gopher found a shiny red button in the grass near the river.
"What does this button do?" asked Pip. The owl said, "Do not press it!"
But Pip was curious, and the button was very shiny, so Pip pressed it anyway.
There was a loud sound and then all the lights in the forest turned on at once.
The animals were happy because they could play all night long with their friends.
The mother bear said that it was time to sleep, and everyone went back to their homes.
Lily and Tom went to the park to play with the ball. They were very happy there.
She wanted to share the toy with him, and he said thank you and gave her a hug.
""".splitlines()

TEXTS = ["Once upon a time", "the little gopher", "hello", "a", "", " ", "  two  spaces ",
         "trailing space ", "line one\nline two", "tab\there", "1234567890", "don't, \"stop\"!",
         "caf\u00e9", "\u0928\u092e\u0938\u094d\u0924\u0947", "gopher \U0001F439 time", "<s>not special</s>",
         "ZZZ qqq XJ", "thethethe", "zlllz pppp", "There was a button. There was a button."]


def build_vocab():
    buf = io.BytesIO()
    spm.SentencePieceTrainer.train(sentence_iterator=iter(CORPUS * 20), model_writer=buf,
        vocab_size=VOCAB, model_type="bpe", byte_fallback=True, character_coverage=1.0,
        unk_id=0, bos_id=1, eos_id=2, pad_id=-1, minloglevel=2)
    sp = spm.SentencePieceProcessor(model_proto=buf.getvalue())
    assert sp.vocab_size() == VOCAB
    toks, scores, types = [], [], []
    for i in range(VOCAB):
        toks.append(sp.id_to_piece(i).encode()); scores.append(sp.get_score(i))
        types.append(2 if i == 0 else 3 if i in (1, 2) else 6 if sp.is_byte(i) else 1)
    return toks, scores, types


def build_weights():
    r = np.random.default_rng(7)
    n = lambda rows, cols, s: (r.standard_normal((rows, cols)) * s).astype(np.float32)
    s = 1 / np.sqrt(DIM)
    w = {"token_embd.weight": n(VOCAB, DIM, 1.0)}
    for l in range(LAYERS):
        p = f"blk.{l}."
        w[p + "attn_norm.weight"] = (1 + 0.2 * r.standard_normal(DIM)).astype(np.float32)
        w[p + "attn_q.weight"] = n(DIM, DIM, 2 * s)
        w[p + "attn_k.weight"] = n(KV_HEADS * HEAD_DIM, DIM, 2 * s)
        w[p + "attn_v.weight"] = n(KV_HEADS * HEAD_DIM, DIM, 2 * s)
        w[p + "attn_output.weight"] = n(DIM, DIM, 2 * s)
        w[p + "ffn_norm.weight"] = (1 + 0.2 * r.standard_normal(DIM)).astype(np.float32)
        w[p + "ffn_gate.weight"] = n(FF, DIM, 2 * s)
        w[p + "ffn_up.weight"] = n(FF, DIM, 2 * s)
        w[p + "ffn_down.weight"] = n(DIM, FF, 2 * s)
    w["output_norm.weight"] = (1 + 0.2 * r.standard_normal(DIM)).astype(np.float32)
    w["output.weight"] = n(VOCAB, DIM, 3 * s)
    return w


def write(path, vocab, weights, q8):
    g = gguf.GGUFWriter(path, "llama")
    g.add_name("kvetch-test-random"); g.add_context_length(CTX); g.add_embedding_length(DIM)
    g.add_block_count(LAYERS); g.add_feed_forward_length(FF); g.add_head_count(HEADS)
    g.add_head_count_kv(KV_HEADS); g.add_layer_norm_rms_eps(EPS); g.add_rope_freq_base(BASE)
    g.add_rope_dimension_count(HEAD_DIM); g.add_vocab_size(VOCAB)
    toks, scores, types = vocab
    g.add_tokenizer_model("llama"); g.add_token_list(toks); g.add_token_scores(scores)
    g.add_token_types(types); g.add_bos_token_id(1); g.add_eos_token_id(2); g.add_unk_token_id(0)
    Q = gguf.GGMLQuantizationType.Q8_0
    for name, a in weights.items():
        if q8 and a.ndim == 2:
            g.add_tensor(name, gguf.quants.quantize(a, Q), raw_dtype=Q)
        else:
            g.add_tensor(name, a)
    g.write_header_to_file(); g.write_kv_data_to_file(); g.write_tensors_to_file(); g.close()


def softmax(x):
    e = np.exp(x - x.max()); return e / e.sum()

def rmsnorm(x, w):
    return x / np.sqrt(np.mean(x * x) + EPS) * w

def rope(x, pos):
    x = x.copy(); d = len(x)
    for i in range(0, d, 2):
        a = pos * BASE ** (-i / d); c, s = np.cos(a), np.sin(a)
        x[i], x[i + 1] = x[i] * c - x[i + 1] * s, x[i] * s + x[i + 1] * c
    return x

def numpy_forward(w, tokens):
    w = {k: v.astype(np.float64) for k, v in w.items()}
    T, trace = len(tokens), []
    t = lambda name, pos, v: trace.append({"name": name, "pos": pos, "v": v.copy()})
    X = [w["token_embd.weight"][i].copy() for i in tokens]
    for p in range(T): t("embd", p, X[p])
    for l in range(LAYERS):
        b = lambda n: w[f"blk.{l}.{n}.weight"]
        K, V = [], []
        for p in range(T):
            h = rmsnorm(X[p], b("attn_norm")); t(f"l{l}.attn_norm", p, h)
            q = (b("attn_q") @ h).reshape(HEADS, HEAD_DIM)
            k = (b("attn_k") @ h).reshape(KV_HEADS, HEAD_DIM)
            V.append((b("attn_v") @ h).reshape(KV_HEADS, HEAD_DIM))
            q = np.stack([rope(r, p) for r in q]); K.append(np.stack([rope(r, p) for r in k]))
            t(f"l{l}.q_rope", p, q.ravel()); t(f"l{l}.k_rope", p, K[p].ravel())
            out = np.zeros((HEADS, HEAD_DIM))
            for hd in range(HEADS):
                g = hd // (HEADS // KV_HEADS)
                a = softmax(np.array([q[hd] @ K[j][g] for j in range(p + 1)]) / np.sqrt(HEAD_DIM))
                out[hd] = sum(a[j] * V[j][g] for j in range(p + 1))
            o = b("attn_output") @ out.ravel(); t(f"l{l}.attn_out", p, o)
            X[p] = X[p] + o
            h = rmsnorm(X[p], b("ffn_norm")); gate = b("ffn_gate") @ h
            o = b("ffn_down") @ (gate / (1 + np.exp(-gate)) * (b("ffn_up") @ h)); t(f"l{l}.ffn_out", p, o)
            X[p] = X[p] + o; t(f"l{l}.out", p, X[p])
    L = []
    for p in range(T):
        h = rmsnorm(X[p], w["output_norm.weight"]); t("norm", p, h); L.append(w["output.weight"] @ h)
    return np.array(L), trace


def llama(path):
    return llama_cpp.Llama(path, n_ctx=CTX, logits_all=True, verbose=False, n_threads=1,
                           type_k=0, type_v=0)  # F32 KV cache: the default F16 adds error

def rnd(a): return [float(f"{x:.7g}") for x in np.asarray(a).ravel()]
def dump(name, obj):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f: json.dump(obj, f, ensure_ascii=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    vocab, weights = build_vocab(), build_weights()
    write(F32, vocab, weights, False); write(Q8, vocab, weights, True)
    lm = llama(F32)
    dump("tokenizer.json", [{"text": s, "ids": lm.tokenize(s.encode(), add_bos=True, special=False)} for s in TEXTS])

    toks = lm.tokenize(b"the little gopher", add_bos=True, special=False)[:8]
    lm.reset(); lm.eval(toks); ref = np.array(lm.scores[:len(toks)])
    mine, trace = numpy_forward(weights, toks)
    print("tokens", toks, " numpy vs llama.cpp max |diff|:", np.abs(mine - ref).max(), " logit std:", ref.std())
    assert np.abs(mine - ref).max() < 1e-3
    dump("logits.json", {"tokens": toks, "logits": [rnd(r) for r in ref]})
    dump("trace.json", {"tokens": toks, "trace": [{**e, "v": rnd(e["v"])} for e in trace if e["pos"] in (0, 3)]})

    deq = {k: (gguf.quants.dequantize(gguf.quants.quantize(v, gguf.GGMLQuantizationType.Q8_0),
               gguf.GGMLQuantizationType.Q8_0) if v.ndim == 2 else v) for k, v in weights.items()}
    q, _ = numpy_forward(deq, toks)
    lq = llama(Q8); lq.eval(toks)
    print("q8 numpy vs llama.cpp:", np.abs(q - np.array(lq.scores[:len(toks)])).max(), " q8 vs f32:", np.abs(q - ref).max())
    dump("logits_q8.json", {"tokens": toks, "logits": [rnd(r) for r in q]})

    ids, margins = list(toks), []
    for _ in range(24):
        lm.reset(); lm.eval(ids); s = np.array(lm.scores[len(ids) - 1]); top = np.sort(s)[-2:]
        margins.append(top[1] - top[0]); ids.append(int(s.argmax()))
    print("greedy", ids[len(toks):], " smallest margin:", min(margins))
    dump("greedy.json", {"prompt": toks, "next": ids[len(toks):]})

    r = np.random.default_rng(3); x = r.standard_normal(16); w = r.standard_normal(16)
    m = r.standard_normal((5, 16)); big = np.array([1000., 1001., 999.])
    dump("ops.json", {"x": rnd(x), "w": rnd(w), "m": rnd(m), "dot": float(x @ w), "matvec": rnd(m @ x),
        "softmax": rnd(softmax(x)), "softmax_big_in": rnd(big), "softmax_big": rnd(softmax(big)),
        "rmsnorm": rnd(rmsnorm(x, w)), "silu": rnd(x / (1 + np.exp(-x))),
        "rope": [{"pos": p, "v": rnd(rope(x, p))} for p in (0, 1, 7, 500)]})

if __name__ == "__main__":
    main()
