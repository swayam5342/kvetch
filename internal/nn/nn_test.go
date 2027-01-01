package nn

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/swayam5342/kvetch/internal/gguf"
	"github.com/swayam5342/kvetch/internal/todo"
)

type golden struct {
	X, W, M, Matvec, Softmax, RMSNorm, SiLU []float32
	Dot                                     float32
	SoftmaxBigIn                            []float32 `json:"softmax_big_in"`
	SoftmaxBig                              []float32 `json:"softmax_big"`
	Rope                                    []struct {
		Pos int
		V   []float32
	}
}

func load(t *testing.T) (g golden) {
	t.Helper()
	b, err := os.ReadFile("../../testdata/ops.json")
	if err == nil {
		err = json.Unmarshal(b, &g)
	}
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func near(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d values, want %d", name, len(got), len(want))
	}
	for i := range want {
		// Written so that a NaN fails.
		if !(math.Abs(float64(got[i]-want[i])) <= 2e-5) {
			t.Fatalf("%s: index %d: got %g, want %g", name, i, got[i], want[i])
		}
	}
}

func TestM2_Dot(t *testing.T) {
	defer todo.Skip(t)
	g := load(t)
	near(t, "Dot", []float32{Dot(g.X, g.W)}, []float32{g.Dot})
}

func TestM2_MatVec(t *testing.T) {
	defer todo.Skip(t)
	g := load(t)
	dst := slices.Repeat([]float32{99}, 5) // old contents must not leak through
	MatVec(dst, g.M, g.X)
	near(t, "MatVec", dst, g.Matvec)
}

func TestM2_Softmax(t *testing.T) {
	defer todo.Skip(t)
	g := load(t)
	Softmax(g.X)
	near(t, "Softmax", g.X, g.Softmax)
	Softmax(g.SoftmaxBigIn)
	near(t, "Softmax with large inputs", g.SoftmaxBigIn, g.SoftmaxBig)
}

func TestM2_RMSNorm(t *testing.T) {
	defer todo.Skip(t)
	g := load(t)
	dst := make([]float32, len(g.X))
	RMSNorm(dst, g.X, g.W, 1e-5)
	near(t, "RMSNorm", dst, g.RMSNorm)
	RMSNorm(g.X, g.X, g.W, 1e-5)
	near(t, "RMSNorm in place", g.X, g.RMSNorm)
}

func TestM2_SiLU(t *testing.T) {
	defer todo.Skip(t)
	g := load(t)
	SiLU(g.X)
	near(t, "SiLU", g.X, g.SiLU)
}

func TestM2_RoPE(t *testing.T) {
	defer todo.Skip(t)
	g := load(t)
	for _, c := range g.Rope {
		x := slices.Clone(g.X)
		RoPE(x, c.Pos, 10000)
		for i := range x {
			// Looser than the rest: float32 angles lose precision at pos 500.
			if !(math.Abs(float64(x[i]-c.V[i])) <= 2e-4) {
				t.Fatalf("RoPE pos %d: index %d: got %g, want %g", c.Pos, i, x[i], c.V[i])
			}
		}
	}
}

func TestM0_Half(t *testing.T) {
	for h, want := range map[uint16]float32{0x3c00: 1, 0xc000: -2, 0x3555: 0.33325195, 0x0001: 5.9604645e-08, 0x7bff: 65504} {
		if got := Half(h); got != want {
			t.Errorf("Half(%#x) = %g, want %g", h, got, want)
		}
	}
}

// Q8 must match the F32 matrix it was made from, up to rounding error.
func TestM6_Q8(t *testing.T) {
	defer todo.Skip(t)
	open := func(path string) Matrix {
		f, err := gguf.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		ten, _ := f.Tensor("blk.0.ffn_down.weight")
		m, err := NewMatrix(ten)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	f32, q8 := open("../../testdata/tiny-f32.gguf"), open("../../testdata/tiny-q8_0.gguf")

	a, b := make([]float32, f32.Cols()), make([]float32, f32.Cols())
	for r := range f32.Rows() {
		f32.Row(a, r)
		q8.Row(b, r)
		for i := range a {
			if !(math.Abs(float64(a[i]-b[i])) <= 0.01) {
				t.Fatalf("row %d col %d: got %g, want about %g", r, i, b[i], a[i])
			}
		}
	}

	x := make([]float32, q8.Cols())
	for i := range x {
		x[i] = float32(i%7) - 3
	}
	got := make([]float32, q8.Rows())
	q8.MulVec(got, x)
	for r := range got {
		q8.Row(b, r)
		var want float64
		for i := range b {
			want += float64(b[i]) * float64(x[i])
		}
		if !(math.Abs(float64(got[r])-want) <= 1e-4) {
			t.Fatalf("MulVec row %d: got %g, want %g", r, got[r], want)
		}
	}
}

// Unrolled and split loops must give what a plain loop gives, whatever the size.
func TestM7_MulVec(t *testing.T) {
	check := func(m Matrix) {
		x, row := make([]float32, m.Cols()), make([]float32, m.Cols())
		for i := range x {
			x[i] = float32(i%7) - 3
		}
		got := slices.Repeat([]float32{99}, m.Rows())
		m.MulVec(got, x)
		for r := range got {
			m.Row(row, r)
			var want float64
			for i := range row {
				want += float64(row[i]) * float64(x[i])
			}
			if !(math.Abs(float64(got[r])-want) <= 1e-2) {
				t.Fatalf("%T %dx%d row %d: got %g, want %g", m, m.Rows(), m.Cols(), r, got[r], want)
			}
		}
	}
	for _, s := range [][2]int{{1, 1}, {3, 7}, {5, 8}, {4, 13}, {301, 333}, {2, 40001}} {
		v := make([]float32, s[0]*s[1])
		for i := range v {
			v[i] = float32(i%11)/8 - 0.5
		}
		check(&Dense{s[0], s[1], v})
	}
	for _, s := range [][2]int{{1, 32}, {3, 64}, {301, 352}} {
		q := &Q8{s[0], s[1], make([]byte, s[0]*s[1]/q8Len*q8Size)}
		for i := range q.data {
			q.data[i] = byte(i * 7)
			if i%q8Size == 1 {
				q.data[i] = 0x20 // keeps the scale near 0.01
			}
		}
		check(q)
	}
}

func BenchmarkQ8MulVec(b *testing.B) {
	const n = 288
	m := &Q8{n, n, make([]byte, n*n/q8Len*q8Size)}
	x, dst := make([]float32, n), make([]float32, n)
	b.SetBytes(n * n)
	for b.Loop() {
		m.MulVec(dst, x)
	}
}

func BenchmarkMatVec(b *testing.B) {
	defer func() {
		if r := recover(); r != nil {
			b.Skip(r)
		}
	}()
	const n = 288 // the width of stories15M
	m, x, dst := make([]float32, n*n), make([]float32, n), make([]float32, n)
	b.SetBytes(n * n * 4)
	for b.Loop() {
		MatVec(dst, m, x)
	}
}
