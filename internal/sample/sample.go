// Package sample picks the next token from the model's logits.
package sample

import (
	"cmp"
	"math/rand/v2"
	"slices"

	"github.com/swayam5342/kvetch/internal/nn"
)

// Candidate is a token that could come next.
type Candidate struct {
	ID int
	P  float32
}

func total(c []Candidate) (sum float32) {
	for _, x := range c {
		sum += x.P
	}
	return sum
}

// Greedy returns the index of the largest logit, the first one on a tie.
func Greedy(logits []float32) int {
	best := 0
	for i, v := range logits {
		if v > logits[best] {
			best = i
		}
	}
	return best
}

// Candidates divides the logits by temperature, applies softmax, and returns
// every token sorted from most to least likely. temperature is above 0.
// It does not change logits.
func Candidates(logits []float32, temperature float32) []Candidate {
	// Subtracting the largest first keeps a tiny temperature from overflowing.
	top := slices.Max(logits)
	p := make([]float32, len(logits))
	for i, v := range logits {
		p[i] = (v - top) / temperature
	}
	nn.Softmax(p)
	c := make([]Candidate, len(p))
	for i := range p {
		c[i] = Candidate{i, p[i]}
	}
	slices.SortStableFunc(c, func(a, b Candidate) int { return cmp.Compare(b.P, a.P) })
	return c
}

// TopK keeps the k most likely candidates. k <= 0 keeps them all.
func TopK(c []Candidate, k int) []Candidate {
	if k <= 0 {
		return c
	}
	return c[:min(k, len(c))]
}

// TopP keeps the shortest prefix whose probabilities add up to at least p
// times the total, and always at least one. p >= 1 keeps them all. The total
// is not 1 if TopK ran first.
func TopP(c []Candidate, p float32) []Candidate {
	if p >= 1 {
		return c
	}
	want := p * total(c)
	var sum float32
	for i := range c {
		sum += c[i].P
		if sum >= want {
			return c[:i+1]
		}
	}
	return c
}

// Pick chooses a candidate in proportion to its probability. r is a random
// number in [0, 1). The probabilities need not add up to 1.
func Pick(c []Candidate, r float32) int {
	target := r * total(c)
	var sum float32
	for _, x := range c {
		sum += x.P
		if sum > target {
			return x.ID
		}
	}
	return c[len(c)-1].ID // rounding left nothing chosen
}

// Sampler chains the steps above.
type Sampler struct {
	Temperature float32 // 0 means greedy
	TopK        int
	TopP        float32
	rng         *rand.Rand
}

// New returns a Sampler. The same seed gives the same choices.
func New(temperature float32, topK int, topP float32, seed uint64) *Sampler {
	return &Sampler{temperature, topK, topP, rand.New(rand.NewPCG(seed, 0))}
}

// Next picks a token.
func (s *Sampler) Next(logits []float32) int {
	if s.Temperature <= 0 {
		return Greedy(logits)
	}
	c := Candidates(logits, s.Temperature)
	return Pick(TopP(TopK(c, s.TopK), s.TopP), s.rng.Float32())
}
