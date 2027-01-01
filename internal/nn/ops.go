// Package nn holds the maths: small functions on float32 slices.
//
// Dot and MatVec take nearly all the running time, so only they are tuned.
package nn

import (
	"math"
	"runtime"
	"slices"
	"sync"
)

// Dot returns the sum of a[i]*b[i]. The slices have equal length.
func Dot(a, b []float32) float32 {
	// Separate sums let the CPU overlap the additions. Array pointers remove
	// the bounds checks.
	var s0, s1, s2, s3, s4, s5, s6, s7 float32
	for len(a) >= 8 && len(b) >= 8 {
		p, q := (*[8]float32)(a), (*[8]float32)(b)
		s0 += p[0] * q[0]
		s1 += p[1] * q[1]
		s2 += p[2] * q[2]
		s3 += p[3] * q[3]
		s4 += p[4] * q[4]
		s5 += p[5] * q[5]
		s6 += p[6] * q[6]
		s7 += p[7] * q[7]
		a, b = a[8:], b[8:]
	}
	sum := (s0 + s1 + s2 + s3) + (s4 + s5 + s6 + s7)
	for i, v := range a {
		sum += v * b[i]
	}
	return sum
}

// MatVec computes dst = m·x. m is row-major with len(dst) rows and len(x)
// columns. dst does not overlap x.
func MatVec(dst, m, x []float32) {
	n := len(x)
	if w := workers(len(dst), n); w > 1 {
		split(len(dst), w, func(lo, hi int) { matVec(dst[lo:hi], m[lo*n:hi*n], x) })
		return
	}
	matVec(dst, m, x)
}

func matVec(dst, m, x []float32) {
	n := len(x)
	for i := range dst {
		dst[i] = Dot(m[i*n:(i+1)*n], x)
	}
}

// minWork is how many weights make a goroutine worth starting.
const minWork = 1 << 14

// workers returns how many goroutines to use for a matrix. It is 1 for small
// matrices, and always in WASM, which has one thread.
func workers(rows, cols int) int {
	return max(1, min(runtime.GOMAXPROCS(0), rows, rows*cols/minWork))
}

// split runs f on w equal ranges of rows at once, and waits for them all.
func split(rows, w int, f func(lo, hi int)) {
	var wg sync.WaitGroup
	for i := range w - 1 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			f(i*rows/w, (i+1)*rows/w)
		}()
	}
	f((w-1)*rows/w, rows)
	wg.Wait()
}

// Softmax turns x into probabilities, in place. It must not overflow when the
// inputs are large.
func Softmax(x []float32) {
	top := slices.Max(x)
	var sum float32
	for i, v := range x {
		x[i] = float32(math.Exp(float64(v - top)))
		sum += x[i]
	}
	for i := range x {
		x[i] /= sum
	}
}

// RMSNorm computes dst[i] = w[i] * x[i] / sqrt(mean(x²) + eps).
// dst may be the same slice as x.
func RMSNorm(dst, x, w []float32, eps float32) {
	scale := 1 / float32(math.Sqrt(float64(Dot(x, x)/float32(len(x))+eps)))
	for i, v := range x {
		dst[i] = w[i] * v * scale
	}
}

// SiLU computes x*sigmoid(x) for each element, in place.
func SiLU(x []float32) {
	for i, v := range x {
		x[i] = v / (1 + float32(math.Exp(float64(-v))))
	}
}

// RoPE rotates one attention head's vector for position pos, in place.
//
// Each adjacent pair (x[i], x[i+1]), i even, is a 2-D point. Rotate it by the
// angle pos * base^(-i/len(x)).
func RoPE(x []float32, pos int, base float32) {
	for i := 0; i < len(x); i += 2 {
		angle := float64(pos) * math.Pow(float64(base), -float64(i)/float64(len(x)))
		sin64, cos64 := math.Sincos(angle)
		sin, cos := float32(sin64), float32(cos64)
		a, b := x[i], x[i+1]
		x[i], x[i+1] = a*cos-b*sin, a*sin+b*cos
	}
}
