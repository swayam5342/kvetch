package gguf

import (
	"encoding/binary"
	"os"
	"testing"
)

const fixture = "../../testdata/tiny-f32.gguf"

func TestM0_ParseFixture(t *testing.T) {
	f, err := Open(fixture)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := f.String("general.architecture"); got != "llama" {
		t.Errorf("architecture = %q", got)
	}
	if got, _ := f.Int("llama.embedding_length"); got != 64 {
		t.Errorf("embedding_length = %d", got)
	}
	toks, _ := f.Strings("tokenizer.ggml.tokens")
	if len(toks) != 384 || toks[1] != "<s>" {
		t.Errorf("got %d tokens", len(toks))
	}
	q, ok := f.Tensor("blk.1.ffn_gate.weight")
	if !ok || q.Dims[0] != 64 || q.Dims[1] != 96 || len(q.Data) != 64*96*4 {
		t.Errorf("blk.1.ffn_gate.weight = %+v", q)
	}
}

func TestM0_TruncatedFilesFail(t *testing.T) {
	b, err := os.ReadFile(fixture)
	if err != nil {
		t.Fatal(err)
	}
	for n := 0; n < len(b); n += 1 + n/50 {
		if _, err := Parse(b[:n]); err == nil {
			t.Fatalf("no error for a file cut to %d bytes", n)
		}
	}
}

// Run with: make fuzz
func FuzzParse(f *testing.F) {
	// A small valid file: one string, one string array and one 32x1 Q8_0 tensor.
	le := binary.LittleEndian
	str := func(b []byte, s string) []byte { return append(le.AppendUint64(b, uint64(len(s))), s...) }
	b := le.AppendUint32([]byte("GGUF"), 3)
	b = le.AppendUint64(le.AppendUint64(b, 1), 2)
	b = str(le.AppendUint32(str(b, "a"), 8), "x")
	b = le.AppendUint64(le.AppendUint32(le.AppendUint32(str(b, "l"), 9), 8), 2)
	b = le.AppendUint32(str(str(str(b, "p"), "q"), "t"), 2)
	b = le.AppendUint64(le.AppendUint64(b, 32), 1)
	b = le.AppendUint64(le.AppendUint32(b, uint32(Q8_0)), 0)
	b = append(b, make([]byte, 31+34)...)
	if _, err := Parse(b); err != nil {
		f.Fatal(err)
	}
	f.Add(b)
	f.Fuzz(func(t *testing.T, b []byte) {
		if file, err := Parse(b); err == nil {
			for _, x := range file.Tensors {
				if size, ok, err := x.byteSize(); err != nil || ok && uint64(len(x.Data)) != size {
					t.Fatalf("tensor %q has %d bytes, want %d", x.Name, len(x.Data), size)
				}
			}
		}
	})
}
