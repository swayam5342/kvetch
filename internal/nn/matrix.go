package nn

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/swayam5342/kvetch/internal/gguf"
)

// Matrix is a weight matrix. The model only sees this interface, so quantized
// weights drop in later without touching the forward pass.
type Matrix interface {
	Rows() int
	Cols() int
	// MulVec computes dst = M·x, with len(dst) == Rows and len(x) == Cols.
	MulVec(dst, x []float32)
	// Row copies row i into dst. The token embedding lookup uses it.
	Row(dst []float32, i int)
}

// NewMatrix wraps a 2-D tensor. It is complete.
func NewMatrix(t *gguf.Tensor) (Matrix, error) {
	if len(t.Dims) != 2 || t.Dims[0] > math.MaxInt32 || t.Dims[1] > math.MaxInt32 {
		return nil, fmt.Errorf("nn: tensor %q has shape %v, want a matrix", t.Name, t.Dims)
	}
	rows, cols := int(t.Dims[1]), int(t.Dims[0])
	switch t.Type {
	case gguf.F32, gguf.F16:
		v, err := Floats(t)
		if err != nil {
			return nil, err
		}
		return &Dense{rows, cols, v}, nil
	case gguf.Q8_0:
		return &Q8{rows, cols, t.Data}, nil
	}
	return nil, fmt.Errorf("nn: tensor %q has type %s, which is not supported", t.Name, t.Type)
}

// Floats converts an F32 or F16 tensor to float32s. It is complete.
func Floats(t *gguf.Tensor) ([]float32, error) {
	le := binary.LittleEndian
	switch t.Type {
	case gguf.F32:
		v := make([]float32, len(t.Data)/4)
		for i := range v {
			v[i] = math.Float32frombits(le.Uint32(t.Data[4*i:]))
		}
		return v, nil
	case gguf.F16:
		v := make([]float32, len(t.Data)/2)
		for i := range v {
			v[i] = Half(le.Uint16(t.Data[2*i:]))
		}
		return v, nil
	}
	return nil, fmt.Errorf("nn: tensor %q has type %s, want F32 or F16", t.Name, t.Type)
}

// Half converts an IEEE 754 half-precision float. It is complete.
func Half(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp, frac := uint32(h>>10)&0x1f, uint32(h)&0x3ff
	switch exp {
	case 0: // zero or subnormal: frac * 2^-24
		v := float32(frac) * (1.0 / (1 << 24))
		return math.Float32frombits(math.Float32bits(v) | sign)
	case 31: // infinity or NaN
		return math.Float32frombits(sign | 0xff<<23 | frac<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | frac<<13)
}

// Dense is an unquantized matrix, stored row by row.
type Dense struct {
	rows, cols int
	V          []float32
}

func (m *Dense) Rows() int                { return m.rows }
func (m *Dense) Cols() int                { return m.cols }
func (m *Dense) MulVec(dst, x []float32)  { MatVec(dst, m.V, x) }
func (m *Dense) Row(dst []float32, i int) { copy(dst, m.V[i*m.cols:(i+1)*m.cols]) }

// Q8 is a Q8_0 matrix. Each row is a run of 34-byte blocks. A block holds 32
// values: a little-endian half-precision scale, then 32 int8s. The value of
// element j is scale * q[j].
type Q8 struct {
	rows, cols int
	data       []byte
}

const q8Len, q8Size = 32, 34 // values and bytes in a block

// row returns the blocks of row i. The parser has checked that cols is a
// multiple of q8Len.
func (m *Q8) row(i int) []byte {
	n := m.cols / q8Len * q8Size
	return m.data[i*n : (i+1)*n]
}

func q8Scale(block []byte) float32 { return Half(binary.LittleEndian.Uint16(block)) }

func (m *Q8) Rows() int { return m.rows }
func (m *Q8) Cols() int { return m.cols }

func (m *Q8) MulVec(dst, x []float32) {
	if w := workers(m.rows, m.cols); w > 1 {
		split(m.rows, w, func(lo, hi int) { m.mulRows(dst, x, lo, hi) })
		return
	}
	m.mulRows(dst, x, 0, m.rows)
}

// q8Float converts a byte holding an int8. Looking it up is faster than
// converting it.
var q8Float = func() (t [256]float32) {
	for i := range t {
		t[i] = float32(int8(i))
	}
	return t
}()

func (m *Q8) mulRows(dst, x []float32, lo, hi int) {
	for i := lo; i < hi; i++ {
		row, x := m.row(i), x
		var sum float32
		for len(row) >= q8Size && len(x) >= q8Len {
			q, v := (*[q8Len]byte)(row[2:]), (*[q8Len]float32)(x)
			var s0, s1, s2, s3 float32
			for k := 0; k < q8Len; k += 4 {
				s0 += q8Float[q[k]] * v[k]
				s1 += q8Float[q[k+1]] * v[k+1]
				s2 += q8Float[q[k+2]] * v[k+2]
				s3 += q8Float[q[k+3]] * v[k+3]
			}
			sum += q8Scale(row) * (s0 + s1 + s2 + s3)
			row, x = row[q8Size:], x[q8Len:]
		}
		dst[i] = sum
	}
}

func (m *Q8) Row(dst []float32, i int) {
	row := m.row(i)
	for j := range m.cols {
		b := row[j/q8Len*q8Size:]
		dst[j] = q8Scale(b) * float32(int8(b[2+j%q8Len]))
	}
}
