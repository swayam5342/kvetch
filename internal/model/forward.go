package model

import (
	"fmt"
	"math"

	"github.com/swayam5342/kvetch/internal/nn"
)

// Trace, when not nil, receives intermediate values so that a test can find
// the first place your numbers go wrong. Call it with these names, for each
// position and for each layer N:
//
//	embd          the token's embedding
//	lN.attn_norm  x after the attention RMSNorm
//	lN.q_rope     all query heads, after RoPE
//	lN.k_rope     all key heads, after RoPE
//	lN.attn_out   the attention output, before it is added to x
//	lN.ffn_out    the feed-forward output, before it is added to x
//	lN.out        x at the end of the layer
//	norm          x after the final RMSNorm
//
// v may be reused after the call returns.
type Trace func(name string, pos int, v []float32)

func (t Trace) layer(l int, name string, pos int, v []float32) {
	if t != nil {
		t(fmt.Sprintf("l%d.%s", l, name), pos, v)
	}
}

// rope rotates each head in x.
func (m *Model) rope(x []float32, pos int) {
	for i := 0; i < len(x); i += m.HeadDim {
		nn.RoPE(x[i:i+m.HeadDim], pos, m.RopeBase)
	}
}

// addScaled computes dst += s*x.
func addScaled(dst, x []float32, s float32) {
	for i, v := range x {
		dst[i] += s * v
	}
}

// Forward runs the whole sequence at once, with no cache, and returns the
// logits for every position. tokens is not empty and every id is in range.
//
// This is the slow, obvious version, kept to compare Session.Step against.
func (m *Model) Forward(tokens []int, trace Trace) [][]float32 {
	d, kv := m.HeadDim, m.KVHeads*m.HeadDim
	xs := make([][]float32, len(tokens))
	for pos, tok := range tokens {
		xs[pos] = make([]float32, m.Dim)
		m.Embed.Row(xs[pos], tok)
		if trace != nil {
			trace("embd", pos, xs[pos])
		}
	}
	h := make([]float32, m.Dim)
	out := make([]float32, m.Dim)
	gate, up := make([]float32, m.FF), make([]float32, m.FF)
	for l := range m.Blocks {
		b := &m.Blocks[l]
		qs, ks, vs := make([][]float32, len(xs)), make([][]float32, len(xs)), make([][]float32, len(xs))
		for pos, x := range xs {
			nn.RMSNorm(h, x, b.AttnNorm, m.NormEps)
			trace.layer(l, "attn_norm", pos, h)
			q, k, v := make([]float32, m.Dim), make([]float32, kv), make([]float32, kv)
			b.Q.MulVec(q, h)
			b.K.MulVec(k, h)
			b.V.MulVec(v, h)
			m.rope(q, pos)
			m.rope(k, pos)
			trace.layer(l, "q_rope", pos, q)
			trace.layer(l, "k_rope", pos, k)
			qs[pos], ks[pos], vs[pos] = q, k, v
		}
		for pos, x := range xs {
			clear(h)
			for i := range m.Heads {
				from := i / m.KVGroup * d
				a := make([]float32, pos+1)
				for j := range a {
					a[j] = nn.Dot(qs[pos][i*d:(i+1)*d], ks[j][from:from+d]) / float32(math.Sqrt(float64(d)))
				}
				nn.Softmax(a)
				for j, p := range a {
					addScaled(h[i*d:(i+1)*d], vs[j][from:from+d], p)
				}
			}
			b.AttnOut.MulVec(out, h)
			trace.layer(l, "attn_out", pos, out)
			addScaled(x, out, 1)

			nn.RMSNorm(h, x, b.FFNNorm, m.NormEps)
			b.Gate.MulVec(gate, h)
			b.Up.MulVec(up, h)
			nn.SiLU(gate)
			for i := range gate {
				gate[i] *= up[i]
			}
			b.Down.MulVec(out, gate)
			trace.layer(l, "ffn_out", pos, out)
			addScaled(x, out, 1)
			trace.layer(l, "out", pos, x)
		}
	}
	logits := make([][]float32, len(xs))
	for pos, x := range xs {
		nn.RMSNorm(x, x, m.OutNorm, m.NormEps)
		if trace != nil {
			trace("norm", pos, x)
		}
		logits[pos] = make([]float32, m.Vocab)
		m.Output.MulVec(logits[pos], x)
	}
	return logits
}

// Session generates text one token at a time.
type Session struct {
	Trace Trace

	m     *Model
	cache *KVCache
	pos   int

	// Scratch buffers, so that Step does not allocate.
	x, h, out, q, k, v, att, gate, up, logits []float32
}

// NewSession starts an empty sequence that can hold up to maxSeq tokens.
func (m *Model) NewSession(maxSeq int) (*Session, error) {
	if maxSeq < 1 || maxSeq > m.Context {
		return nil, fmt.Errorf("model: sequence length %d is outside 1 to %d", maxSeq, m.Context)
	}
	vec := func(n int) []float32 { return make([]float32, n) }
	kv := m.KVHeads * m.HeadDim
	return &Session{
		m: m, cache: NewKVCache(m.Config, maxSeq),
		x: vec(m.Dim), h: vec(m.Dim), out: vec(m.Dim),
		q: vec(m.Dim), k: vec(kv), v: vec(kv), att: vec(maxSeq),
		gate: vec(m.FF), up: vec(m.FF), logits: vec(m.Vocab),
	}, nil
}

// Pos returns how many tokens the session has seen.
func (s *Session) Pos() int { return s.pos }

// Step feeds one token and returns the logits for the next one. The returned
// slice may be reused by the next call.
//
// It must give the same logits as Forward while computing only the new
// position, and return an error when the sequence is full.
func (s *Session) Step(token int) ([]float32, error) {
	if err := s.Feed(token); err != nil {
		return nil, err
	}
	nn.RMSNorm(s.x, s.x, s.m.OutNorm, s.m.NormEps)
	if s.Trace != nil {
		s.Trace("norm", s.pos-1, s.x)
	}
	s.m.Output.MulVec(s.logits, s.x)
	return s.logits, nil
}

// Feed is Step without the logits, which are slow to compute. Use it for every
// prompt token but the last.
func (s *Session) Feed(token int) error {
	if token < 0 || token >= s.m.Vocab {
		return fmt.Errorf("model: token %d is outside the vocabulary", token)
	}
	if s.pos == s.cache.maxSeq {
		return fmt.Errorf("model: the sequence is full at %d tokens", s.pos)
	}
	m, d, pos := s.m, s.m.HeadDim, s.pos
	m.Embed.Row(s.x, token)
	if s.Trace != nil {
		s.Trace("embd", pos, s.x)
	}
	scale := 1 / float32(math.Sqrt(float64(d)))
	for l := range m.Blocks {
		b := &m.Blocks[l]
		nn.RMSNorm(s.h, s.x, b.AttnNorm, m.NormEps)
		s.Trace.layer(l, "attn_norm", pos, s.h)
		b.Q.MulVec(s.q, s.h)
		b.K.MulVec(s.k, s.h)
		b.V.MulVec(s.v, s.h)
		m.rope(s.q, pos)
		m.rope(s.k, pos)
		s.Trace.layer(l, "q_rope", pos, s.q)
		s.Trace.layer(l, "k_rope", pos, s.k)
		s.cache.Put(l, pos, s.k, s.v)

		clear(s.h)
		a := s.att[:pos+1]
		for i := range m.Heads {
			g := i / m.KVGroup
			for j := range a {
				a[j] = nn.Dot(s.q[i*d:(i+1)*d], s.cache.Key(l, j, g)) * scale
			}
			nn.Softmax(a)
			for j, p := range a {
				addScaled(s.h[i*d:(i+1)*d], s.cache.Value(l, j, g), p)
			}
		}
		b.AttnOut.MulVec(s.out, s.h)
		s.Trace.layer(l, "attn_out", pos, s.out)
		addScaled(s.x, s.out, 1)

		nn.RMSNorm(s.h, s.x, b.FFNNorm, m.NormEps)
		b.Gate.MulVec(s.gate, s.h)
		b.Up.MulVec(s.up, s.h)
		nn.SiLU(s.gate)
		for i := range s.gate {
			s.gate[i] *= s.up[i]
		}
		b.Down.MulVec(s.out, s.gate)
		s.Trace.layer(l, "ffn_out", pos, s.out)
		addScaled(s.x, s.out, 1)
		s.Trace.layer(l, "out", pos, s.x)
	}
	s.pos++
	return nil
}
