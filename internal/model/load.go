// Package model runs a Llama-style transformer.
//
// This file reads the configuration and weights.
package model

import (
	"fmt"

	"github.com/swayam5342/kvetch/internal/gguf"
	"github.com/swayam5342/kvetch/internal/nn"
)

// Config is the model's shape.
type Config struct {
	Vocab, Dim, Layers, Heads, KVHeads, FF, Context int

	HeadDim  int // Dim / Heads
	KVGroup  int // Heads / KVHeads: how many query heads share one key/value head
	NormEps  float32
	RopeBase float32
}

// Block is the weights of one transformer layer.
type Block struct {
	AttnNorm []float32
	Q, K, V  nn.Matrix // K and V have KVHeads*HeadDim rows
	AttnOut  nn.Matrix

	FFNNorm        []float32
	Gate, Up, Down nn.Matrix
}

// Model is a loaded model. It is read-only, so sessions can share it.
type Model struct {
	Config
	Embed   nn.Matrix // row i is the embedding of token i
	Blocks  []Block
	OutNorm []float32
	Output  nn.Matrix // Vocab rows, Dim columns
}

// Load builds a Model from a parsed file and checks every tensor's shape.
func Load(f *gguf.File) (*Model, error) {
	if a, _ := f.String("general.architecture"); a != "llama" {
		return nil, fmt.Errorf("model: architecture is %q, only \"llama\" is supported", a)
	}
	l := &loader{f: f}
	c := Config{
		Dim:     l.int("llama.embedding_length"),
		Layers:  l.int("llama.block_count"),
		Heads:   l.int("llama.attention.head_count"),
		FF:      l.int("llama.feed_forward_length"),
		Context: l.int("llama.context_length"),
	}
	c.KVHeads = c.Heads
	if v, ok := f.Int("llama.attention.head_count_kv"); ok {
		c.KVHeads = v
	}
	var ok bool
	if c.NormEps, ok = f.Float("llama.attention.layer_norm_rms_epsilon"); !ok {
		c.NormEps = 1e-5
	}
	if c.RopeBase, ok = f.Float("llama.rope.freq_base"); !ok {
		c.RopeBase = 10000
	}
	if l.err != nil {
		return nil, l.err
	}
	if c.KVHeads == 0 || c.Dim%c.Heads != 0 || c.Heads%c.KVHeads != 0 || c.Dim/c.Heads%2 != 0 {
		return nil, fmt.Errorf("model: bad shape: dim %d, heads %d, kv heads %d", c.Dim, c.Heads, c.KVHeads)
	}
	c.HeadDim, c.KVGroup = c.Dim/c.Heads, c.Heads/c.KVHeads
	if v, ok := f.Int("llama.rope.dimension_count"); ok && v != c.HeadDim {
		return nil, fmt.Errorf("model: partial RoPE (%d of %d) is not supported", v, c.HeadDim)
	}
	if t, ok := f.Tensor("token_embd.weight"); ok && len(t.Dims) == 2 {
		c.Vocab = int(t.Dims[1])
	}

	m := &Model{Config: c}
	m.Embed = l.mat("token_embd.weight", c.Vocab, c.Dim)
	kv := c.KVHeads * c.HeadDim
	for i := 0; i < c.Layers && l.err == nil; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		m.Blocks = append(m.Blocks, Block{
			AttnNorm: l.vec(p+"attn_norm.weight", c.Dim),
			Q:        l.mat(p+"attn_q.weight", c.Dim, c.Dim),
			K:        l.mat(p+"attn_k.weight", kv, c.Dim),
			V:        l.mat(p+"attn_v.weight", kv, c.Dim),
			AttnOut:  l.mat(p+"attn_output.weight", c.Dim, c.Dim),
			FFNNorm:  l.vec(p+"ffn_norm.weight", c.Dim),
			Gate:     l.mat(p+"ffn_gate.weight", c.FF, c.Dim),
			Up:       l.mat(p+"ffn_up.weight", c.FF, c.Dim),
			Down:     l.mat(p+"ffn_down.weight", c.Dim, c.FF),
		})
	}
	m.OutNorm = l.vec("output_norm.weight", c.Dim)
	if _, ok := f.Tensor("output.weight"); ok {
		m.Output = l.mat("output.weight", c.Vocab, c.Dim)
	} else {
		m.Output = m.Embed // "tied" weights
	}
	if l.err != nil {
		return nil, l.err
	}
	return m, nil
}

// loader keeps the first error.
type loader struct {
	f   *gguf.File
	err error
}

func (l *loader) fail(format string, a ...any) {
	if l.err == nil {
		l.err = fmt.Errorf("model: "+format, a...)
	}
}

func (l *loader) int(key string) int {
	v, ok := l.f.Int(key)
	if !ok || v == 0 {
		l.fail("missing or bad %s", key)
	}
	return v
}

func (l *loader) mat(name string, rows, cols int) nn.Matrix {
	t, ok := l.f.Tensor(name)
	if !ok {
		l.fail("missing tensor %s", name)
		return nil
	}
	m, err := nn.NewMatrix(t)
	if err != nil {
		l.fail("%w", err)
		return nil
	}
	if m.Rows() != rows || m.Cols() != cols {
		l.fail("%s is %dx%d, want %dx%d", name, m.Rows(), m.Cols(), rows, cols)
	}
	return m
}

func (l *loader) vec(name string, n int) []float32 {
	t, ok := l.f.Tensor(name)
	if !ok {
		l.fail("missing tensor %s", name)
		return nil
	}
	v, err := nn.Floats(t)
	if err != nil {
		l.fail("%w", err)
		return nil
	}
	if len(v) != n {
		l.fail("%s has %d values, want %d", name, len(v), n)
	}
	return v
}
