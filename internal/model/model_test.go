package model

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/swayam5342/kvetch/internal/gguf"
	"github.com/swayam5342/kvetch/internal/todo"
)

const dir = "../../testdata/"

func load(t testing.TB, name string) *Model {
	t.Helper()
	f, err := gguf.Open(dir + name)
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load(f)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func read(t testing.TB, name string, v any) {
	t.Helper()
	b, err := os.ReadFile(dir + name)
	if err == nil {
		err = json.Unmarshal(b, v)
	}
	if err != nil {
		t.Fatal(err)
	}
}

// diff returns the largest difference, or +Inf for a NaN or a length mismatch.
func diff(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	var d float64
	for i := range a {
		e := math.Abs(float64(a[i] - b[i]))
		if math.IsNaN(e) {
			return math.Inf(1)
		}
		d = max(d, e)
	}
	return d
}

type logits struct {
	Tokens []int
	Logits [][]float32
}

const tol = 1e-3

func TestM0_Load(t *testing.T) {
	m := load(t, "tiny-f32.gguf")
	want := Config{Vocab: 384, Dim: 64, Layers: 2, Heads: 4, KVHeads: 2, FF: 96, Context: 64,
		HeadDim: 16, KVGroup: 2, NormEps: 1e-5, RopeBase: 10000}
	if m.Config != want {
		t.Errorf("got  %+v\nwant %+v", m.Config, want)
	}
}

// Run this one while you write Forward. It reports the first intermediate
// value that is wrong, in the order the values are computed.
func TestM3_Trace(t *testing.T) {
	defer todo.Skip(t)
	var g struct {
		Tokens []int
		Trace  []struct {
			Name string
			Pos  int
			V    []float32
		}
	}
	read(t, "trace.json", &g)
	got := map[string][]float32{}
	load(t, "tiny-f32.gguf").Forward(g.Tokens, func(name string, pos int, v []float32) {
		got[fmt.Sprint(name, " pos ", pos)] = slices.Clone(v)
	})
	for _, e := range g.Trace {
		k := fmt.Sprint(e.Name, " pos ", e.Pos)
		v, ok := got[k]
		if !ok {
			t.Fatalf("%s: trace was not called; everything before it is right", k)
		}
		if len(v) != len(e.V) {
			t.Fatalf("%s: got %d values, want %d", k, len(v), len(e.V))
		}
		if d := diff(v, e.V); d > tol {
			t.Fatalf("%s is the first wrong value (off by up to %.3g)\n got %.4f...\nwant %.4f...", k, d, v[:6], e.V[:6])
		}
	}
}

// The expected logits come from llama.cpp.
func TestM3_Forward(t *testing.T) {
	defer todo.Skip(t)
	var g logits
	read(t, "logits.json", &g)
	got := load(t, "tiny-f32.gguf").Forward(g.Tokens, nil)
	if len(got) != len(g.Logits) {
		t.Fatalf("got logits for %d positions, want %d", len(got), len(g.Logits))
	}
	for p := range got {
		if d := diff(got[p], g.Logits[p]); d > tol {
			t.Errorf("position %d: logits off by up to %.3g", p, d)
		}
	}
}

func TestM4_Cache(t *testing.T) {
	defer todo.Skip(t)
	cfg := load(t, "tiny-f32.gguf").Config
	const seq = 5
	c := NewKVCache(cfg, seq)
	n := cfg.KVHeads * cfg.HeadDim
	val := func(layer, pos, i int) float32 { return float32(layer*10000 + pos*1000 + i) }
	k, v := make([]float32, n), make([]float32, n) // reused, so Put must copy
	for l := range cfg.Layers {
		for p := range seq {
			for i := range n {
				k[i], v[i] = val(l, p, i), -val(l, p, i)
			}
			c.Put(l, p, k, v)
		}
	}
	for l := range cfg.Layers {
		for p := range seq {
			for h := range cfg.KVHeads {
				gk, gv := c.Key(l, p, h), c.Value(l, p, h)
				if len(gk) != cfg.HeadDim || len(gv) != cfg.HeadDim {
					t.Fatalf("got %d and %d values, want %d", len(gk), len(gv), cfg.HeadDim)
				}
				for i := range gk {
					w := val(l, p, h*cfg.HeadDim+i)
					if gk[i] != w || gv[i] != -w {
						t.Fatalf("layer %d pos %d head %d index %d: got %g and %g, want %g and %g", l, p, h, i, gk[i], gv[i], w, -w)
					}
				}
			}
		}
	}
}

func TestM4_StepMatchesLlamaCpp(t *testing.T) {
	defer todo.Skip(t)
	var g logits
	read(t, "logits.json", &g)
	s, err := load(t, "tiny-f32.gguf").NewSession(len(g.Tokens))
	if err != nil {
		t.Fatal(err)
	}
	for p, tok := range g.Tokens {
		got, err := s.Step(tok)
		if err != nil {
			t.Fatal(err)
		}
		if d := diff(got, g.Logits[p]); d > tol {
			t.Errorf("position %d: logits off by up to %.3g", p, d)
		}
	}
	if s.Pos() != len(g.Tokens) {
		t.Errorf("Pos() = %d, want %d", s.Pos(), len(g.Tokens))
	}
	if _, err := s.Step(1); err == nil {
		t.Error("Step on a full session returned no error")
	}
}

// A prompt fed without logits must leave the session as Step would.
func TestM7_Feed(t *testing.T) {
	var g logits
	read(t, "logits.json", &g)
	s, err := load(t, "tiny-f32.gguf").NewSession(len(g.Tokens))
	if err != nil {
		t.Fatal(err)
	}
	last := len(g.Tokens) - 1
	for _, tok := range g.Tokens[:last] {
		if err := s.Feed(tok); err != nil {
			t.Fatal(err)
		}
	}
	got, err := s.Step(g.Tokens[last])
	if err != nil {
		t.Fatal(err)
	}
	if d := diff(got, g.Logits[last]); d > tol {
		t.Errorf("logits off by up to %.3g", d)
	}
	if err := s.Feed(1); err == nil {
		t.Error("Feed on a full session returned no error")
	}
}

// Greedy generation must match llama.cpp token for token.
func TestM4_Greedy(t *testing.T) {
	defer todo.Skip(t)
	var g struct{ Prompt, Next []int }
	read(t, "greedy.json", &g)
	s, err := load(t, "tiny-f32.gguf").NewSession(len(g.Prompt) + len(g.Next))
	if err != nil {
		t.Fatal(err)
	}
	var l []float32
	for _, tok := range g.Prompt {
		if l, err = s.Step(tok); err != nil {
			t.Fatal(err)
		}
	}
	for i, want := range g.Next {
		best := 0
		for j := range l {
			if l[j] > l[best] {
				best = j
			}
		}
		if best != want {
			t.Fatalf("token %d: got %d, want %d", i, best, want)
		}
		if l, err = s.Step(best); err != nil {
			t.Fatal(err)
		}
	}
}

func TestM6_Q8Logits(t *testing.T) {
	defer todo.Skip(t)
	var g logits
	read(t, "logits_q8.json", &g)
	got := load(t, "tiny-q8_0.gguf").Forward(g.Tokens, nil)
	for p := range got {
		if d := diff(got[p], g.Logits[p]); d > tol {
			t.Errorf("position %d: logits off by up to %.3g", p, d)
		}
	}
}

func BenchmarkStep(b *testing.B) {
	defer func() {
		if r := recover(); r != nil {
			b.Skip(r)
		}
	}()
	m := load(b, "tiny-f32.gguf")
	b.ReportAllocs()
	for b.Loop() {
		s, err := m.NewSession(32)
		if err != nil {
			b.Fatal(err)
		}
		for i := range 32 {
			if _, err := s.Step(i + 3); err != nil {
				b.Fatal(err)
			}
		}
	}
	b.ReportMetric(float64(32*b.N)/b.Elapsed().Seconds(), "tok/s")
}
