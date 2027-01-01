// Package gguf reads GGUF v2 and v3 model files. This package is complete.
//
// A GGUF file is: a header, typed key/value metadata, a table describing each
// tensor, padding, then the raw tensor data. All integers are little-endian.
//
// Model files are untrusted input, so every length is checked against the
// bytes that are left before anything is allocated. See FuzzParse.
package gguf

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
)

const (
	magic            = "GGUF"
	defaultAlignment = 32
	maxDims          = 4
	maxArrayDepth    = 4
)

// DType is a tensor's storage format, using ggml's numbering.
type DType uint32

const (
	F32  DType = 0
	F16  DType = 1
	Q4_0 DType = 2
	Q8_0 DType = 8
)

func (d DType) String() string {
	switch d {
	case F32:
		return "F32"
	case F16:
		return "F16"
	case Q4_0:
		return "Q4_0"
	case Q8_0:
		return "Q8_0"
	}
	return fmt.Sprintf("dtype(%d)", uint32(d))
}

// block returns how many elements a block holds and how many bytes it takes.
func (d DType) block() (elems, bytes uint64, ok bool) {
	switch d {
	case F32:
		return 1, 4, true
	case F16:
		return 1, 2, true
	case Q4_0:
		return 32, 2 + 16, true
	case Q8_0:
		return 32, 2 + 32, true
	}
	return 0, 0, false
}

// Tensor is one entry of the tensor table.
type Tensor struct {
	Name string
	Type DType
	// Dims is in ggml order: Dims[0] varies fastest. A weight matrix that maps
	// n inputs to m outputs has Dims = [n, m], stored as m rows of n values.
	Dims []uint64
	// Data aliases the file's bytes. It is nil if Type is not supported.
	Data []byte
}

// KV is one metadata entry. Value is a Go scalar, a string, or a slice:
// []string, []float32, []int32, or []any for other element types.
type KV struct {
	Key   string
	Value any
}

// File is a parsed GGUF file.
type File struct {
	Version uint32
	Meta    []KV
	Tensors []Tensor

	meta    map[string]any
	tensors map[string]*Tensor
}

// Open reads and parses the file at path.
func Open(path string) (*File, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Parse(b)
}

// Parse parses a GGUF file held in memory. The result keeps references to b.
func Parse(b []byte) (*File, error) {
	r := &reader{b: b}
	if string(r.take(4)) != magic {
		return nil, errors.New("gguf: bad magic, not a GGUF file")
	}
	f := &File{Version: r.u32(), meta: map[string]any{}, tensors: map[string]*Tensor{}}
	if r.err == nil && f.Version != 2 && f.Version != 3 {
		return nil, fmt.Errorf("gguf: unsupported version %d (big-endian files are not supported)", f.Version)
	}
	nTensors, nKV := r.u64(), r.u64()

	for i := uint64(0); i < nKV && r.err == nil; i++ {
		key := r.str()
		val := r.value(r.u32(), 0)
		if r.err != nil {
			break
		}
		if _, dup := f.meta[key]; dup {
			return nil, fmt.Errorf("gguf: duplicate key %q", key)
		}
		f.meta[key] = val
		f.Meta = append(f.Meta, KV{key, val})
	}

	var offsets []uint64
	for i := uint64(0); i < nTensors && r.err == nil; i++ {
		t := Tensor{Name: r.str()}
		n := r.u32()
		if n > maxDims {
			return nil, fmt.Errorf("gguf: tensor %q has %d dimensions", t.Name, n)
		}
		for range n {
			t.Dims = append(t.Dims, r.u64())
		}
		t.Type = DType(r.u32())
		offsets = append(offsets, r.u64())
		f.Tensors = append(f.Tensors, t)
	}
	if r.err != nil {
		return nil, r.err
	}

	align := uint64(defaultAlignment)
	if v, ok := f.meta["general.alignment"]; ok {
		a, ok := v.(uint32)
		if !ok || a == 0 || a&(a-1) != 0 {
			return nil, fmt.Errorf("gguf: bad alignment %v", v)
		}
		align = uint64(a)
	}
	base := (uint64(r.off) + align - 1) &^ (align - 1)

	for i := range f.Tensors {
		t := &f.Tensors[i]
		if _, dup := f.tensors[t.Name]; dup {
			return nil, fmt.Errorf("gguf: duplicate tensor %q", t.Name)
		}
		f.tensors[t.Name] = t
		size, ok, err := t.byteSize()
		if err != nil {
			return nil, err
		}
		if !ok {
			continue // unknown dtype: listed, but not loadable
		}
		total := uint64(len(b))
		if base > total || offsets[i] > total-base || size > total-base-offsets[i] {
			return nil, fmt.Errorf("gguf: tensor %q runs past the end of the file", t.Name)
		}
		start := base + offsets[i]
		t.Data = b[start : start+size : start+size]
	}
	return f, nil
}

func (t *Tensor) byteSize() (size uint64, supported bool, err error) {
	per, bytes, ok := t.Type.block()
	if !ok {
		return 0, false, nil
	}
	n := uint64(1)
	for _, d := range t.Dims {
		if d == 0 || n > math.MaxInt64/64/d {
			return 0, false, fmt.Errorf("gguf: tensor %q has a bad shape %v", t.Name, t.Dims)
		}
		n *= d
	}
	if len(t.Dims) > 0 && t.Dims[0]%per != 0 {
		return 0, false, fmt.Errorf("gguf: tensor %q row length %d is not a multiple of %d", t.Name, t.Dims[0], per)
	}
	return n / per * bytes, true, nil
}

// Tensor returns the named tensor.
func (f *File) Tensor(name string) (*Tensor, bool) {
	t, ok := f.tensors[name]
	return t, ok
}

// Value returns the raw metadata value for key.
func (f *File) Value(key string) (any, bool) {
	v, ok := f.meta[key]
	return v, ok
}

// Int returns a non-negative integer value that fits in 31 bits.
func (f *File) Int(key string) (int, bool) {
	var n uint64
	switch v := f.meta[key].(type) {
	case uint8:
		n = uint64(v)
	case uint16:
		n = uint64(v)
	case uint32:
		n = uint64(v)
	case uint64:
		n = v
	case int32:
		n = uint64(int64(v)) // negatives become huge and fail the check below
	case int64:
		n = uint64(v)
	default:
		return 0, false
	}
	if n > math.MaxInt32 {
		return 0, false
	}
	return int(n), true
}

// Float returns a float value.
func (f *File) Float(key string) (float32, bool) {
	switch v := f.meta[key].(type) {
	case float32:
		return v, true
	case float64:
		return float32(v), true
	}
	return 0, false
}

// String returns a string value.
func (f *File) String(key string) (string, bool) {
	v, ok := f.meta[key].(string)
	return v, ok
}

// Strings returns a string array.
func (f *File) Strings(key string) ([]string, bool) {
	v, ok := f.meta[key].([]string)
	return v, ok
}

// Floats returns a float32 array.
func (f *File) Floats(key string) ([]float32, bool) {
	v, ok := f.meta[key].([]float32)
	return v, ok
}

// Int32s returns an int32 array.
func (f *File) Int32s(key string) ([]int32, bool) {
	v, ok := f.meta[key].([]int32)
	return v, ok
}

// reader keeps the first error and returns zero values after it.
type reader struct {
	b   []byte
	off int
	err error
}

func (r *reader) left() uint64 { return uint64(len(r.b) - r.off) }

func (r *reader) take(n uint64) []byte {
	if r.err != nil {
		return nil
	}
	if n > r.left() {
		r.err = fmt.Errorf("gguf: truncated file at byte %d", r.off)
		return nil
	}
	p := r.b[r.off : r.off+int(n)]
	r.off += int(n)
	return p
}

func (r *reader) u32() uint32 {
	if p := r.take(4); p != nil {
		return binary.LittleEndian.Uint32(p)
	}
	return 0
}

func (r *reader) u64() uint64 {
	if p := r.take(8); p != nil {
		return binary.LittleEndian.Uint64(p)
	}
	return 0
}

func (r *reader) str() string { return string(r.take(r.u64())) }

// minSize is the fewest bytes one value of each metadata type can take.
var minSize = [13]uint64{1, 1, 2, 2, 4, 4, 4, 1, 8, 12, 8, 8, 8}

func (r *reader) value(typ uint32, depth int) any {
	if r.err != nil {
		return nil
	}
	if typ >= uint32(len(minSize)) {
		r.err = fmt.Errorf("gguf: unknown metadata type %d", typ)
		return nil
	}
	switch typ {
	case 8:
		return r.str()
	case 9:
		return r.array(depth)
	}
	p := r.take(minSize[typ])
	if p == nil {
		return nil
	}
	le := binary.LittleEndian
	switch typ {
	case 0:
		return p[0]
	case 1:
		return int8(p[0])
	case 2:
		return le.Uint16(p)
	case 3:
		return int16(le.Uint16(p))
	case 4:
		return le.Uint32(p)
	case 5:
		return int32(le.Uint32(p))
	case 6:
		return math.Float32frombits(le.Uint32(p))
	case 7:
		return p[0] != 0
	case 10:
		return le.Uint64(p)
	case 11:
		return int64(le.Uint64(p))
	default: // 12
		return math.Float64frombits(le.Uint64(p))
	}
}

func (r *reader) array(depth int) any {
	typ, n := r.u32(), r.u64()
	if r.err != nil {
		return nil
	}
	if depth >= maxArrayDepth || typ >= uint32(len(minSize)) || n > r.left()/minSize[typ] {
		r.err = fmt.Errorf("gguf: bad array at byte %d", r.off)
		return nil
	}
	switch typ {
	case 8:
		return fill[string](r, typ, n, depth)
	case 6:
		return fill[float32](r, typ, n, depth)
	case 5:
		return fill[int32](r, typ, n, depth)
	}
	return fill[any](r, typ, n, depth)
}

func fill[T any](r *reader, typ uint32, n uint64, depth int) []T {
	var out []T
	for i := uint64(0); i < n; i++ {
		v := r.value(typ, depth+1)
		if r.err != nil {
			return nil
		}
		out = append(out, v.(T))
	}
	return out
}
