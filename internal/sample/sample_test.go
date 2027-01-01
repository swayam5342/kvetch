package sample

import (
	"math"
	"slices"
	"testing"

	"github.com/swayam5342/kvetch/internal/todo"
)

func ids(c []Candidate) (out []int) {
	for _, x := range c {
		out = append(out, x.ID)
	}
	return out
}

func TestM5_Greedy(t *testing.T) {
	defer todo.Skip(t)
	if got := Greedy([]float32{-5, -1, -3, -1}); got != 1 {
		t.Errorf("got %d, want 1", got)
	}
}

func TestM5_Candidates(t *testing.T) {
	defer todo.Skip(t)
	l := []float32{1, 3, 2}
	c := Candidates(l, 0.5)
	if !slices.Equal(ids(c), []int{1, 2, 0}) {
		t.Fatalf("order = %v, want [1 2 0]", ids(c))
	}
	for i, want := range []float64{0.866813, 0.117310, 0.015876} {
		if !(math.Abs(float64(c[i].P)-want) <= 1e-5) {
			t.Errorf("P[%d] = %g, want %g", i, c[i].P, want)
		}
	}
	if !slices.Equal(l, []float32{1, 3, 2}) {
		t.Error("Candidates changed its input")
	}
}

func TestM5_TopK(t *testing.T) {
	defer todo.Skip(t)
	c := []Candidate{{7, .5}, {8, .3}, {9, .2}}
	for k, want := range map[int]int{0: 3, 1: 1, 2: 2, 10: 3} {
		if got := len(TopK(c, k)); got != want {
			t.Errorf("TopK(%d) kept %d, want %d", k, got, want)
		}
	}
}

func TestM5_TopP(t *testing.T) {
	defer todo.Skip(t)
	c := []Candidate{{7, .5}, {8, .25}, {9, .25}}
	for p, want := range map[float32]int{0: 1, 0.4: 1, 0.5: 1, 0.6: 2, 0.8: 3, 1: 3} {
		if got := len(TopP(c, p)); got != want {
			t.Errorf("TopP(%g) kept %d, want %d", p, got, want)
		}
	}
	// The total is 0.5 here, so the first one alone already covers half.
	if got := len(TopP([]Candidate{{7, .25}, {8, .25}}, 0.5)); got != 1 {
		t.Errorf("TopP ignored the total: kept %d, want 1", got)
	}
}

func TestM5_Pick(t *testing.T) {
	defer todo.Skip(t)
	c := []Candidate{{7, .25}, {8, .125}, {9, .125}} // adds up to 0.5
	for r, want := range map[float32]int{0: 7, 0.4: 7, 0.6: 8, 0.8: 9, 0.99999994: 9} {
		if got := Pick(c, r); got != want {
			t.Errorf("Pick(r=%g) = %d, want %d", r, got, want)
		}
	}
}

func TestM5_SeedIsRepeatable(t *testing.T) {
	defer todo.Skip(t)
	run := func(seed uint64) (out []int) {
		s := New(1, 0, 1, seed)
		for range 50 {
			out = append(out, s.Next([]float32{1, 1, 1, 1}))
		}
		return out
	}
	if !slices.Equal(run(1), run(1)) {
		t.Error("the same seed gave different tokens")
	}
	if slices.Equal(run(1), run(2)) {
		t.Error("different seeds gave the same tokens")
	}
}
