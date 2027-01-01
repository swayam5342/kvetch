package engine

import (
	"testing"

	"github.com/swayam5342/kvetch/internal/gguf"
	"github.com/swayam5342/kvetch/internal/todo"
)

func TestM5_Generate(t *testing.T) {
	f, err := gguf.Open("../../testdata/tiny-f32.gguf")
	if err != nil {
		t.Fatal(err)
	}
	e, err := New(f)
	if err != nil {
		t.Fatal(err)
	}
	run := func(o Options) (out string, st Stats) {
		st, err := e.Generate("the little gopher", o, func(b []byte) bool { out += string(b); return true })
		if u, ok := err.(todo.Unimplemented); ok {
			t.Skip(u)
		}
		if err != nil {
			t.Fatal(err)
		}
		return out, st
	}
	a, st := run(Options{MaxTokens: 10})
	b, _ := run(Options{MaxTokens: 10})
	if a == "" || a != b || st.Generated != 10 {
		t.Errorf("greedy runs: %q and %q, %+v", a, b, st)
	}
	// Asking for more than the context holds must stop cleanly.
	if _, st := run(Options{MaxTokens: 1000, Temperature: 1, TopP: 1, Seed: 1}); st.Prompt+st.Generated > e.Model.Context {
		t.Errorf("ran past the context: %+v", st)
	}
}
