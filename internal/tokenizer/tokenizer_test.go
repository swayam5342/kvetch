package tokenizer

import (
	"encoding/json"
	"os"
	"slices"
	"testing"

	"github.com/swayam5342/kvetch/internal/gguf"
	"github.com/swayam5342/kvetch/internal/todo"
)

type testCase struct {
	Text string
	IDs  []int
}

func load(t *testing.T) (*Tokenizer, []testCase) {
	t.Helper()
	f, err := gguf.Open("../../testdata/tiny-f32.gguf")
	if err != nil {
		t.Fatal(err)
	}
	tok, err := New(f)
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile("../../testdata/tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []testCase
	if err := json.Unmarshal(b, &cases); err != nil {
		t.Fatal(err)
	}
	return tok, cases
}

// The expected ids come from llama.cpp.
func TestM1_Encode(t *testing.T) {
	defer todo.Skip(t)
	tok, cases := load(t)
	for _, c := range cases {
		if got := tok.Encode(c.Text); !slices.Equal(got, c.IDs) {
			t.Errorf("Encode(%q)\n got %v %q\nwant %v %q", c.Text, got, pieces(tok, got), c.IDs, pieces(tok, c.IDs))
		}
	}
}

// A prompt that spells a control token must stay text.
func TestM1_EncodeNeverMakesControl(t *testing.T) {
	tok := &Tokenizer{
		Pieces: []string{"<unk>", "<s>", "</s>", Space, "<", "s", ">", "s>"},
		Scores: make([]float32, 8),
		Kinds:  []Kind{Unknown, Control, Control, Normal, Normal, Normal, Normal, Normal},
		IDs:    map[string]int{},
		BOS:    1, EOS: 2,
	}
	for id, p := range tok.Pieces {
		tok.IDs[p] = id
	}
	if got, want := tok.Encode("<s>"), []int{1, 3, 4, 7}; !slices.Equal(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

func TestM1_Decode(t *testing.T) {
	defer todo.Skip(t)
	tok, cases := load(t)
	for _, c := range cases {
		if got := tok.Decode(c.IDs); got != c.Text {
			t.Errorf("Decode(%v) = %q, want %q", c.IDs, got, c.Text)
		}
	}
}

func TestM1_Bytes(t *testing.T) {
	defer todo.Skip(t)
	tok, _ := load(t)
	if got := tok.Bytes(tok.BOS); len(got) != 0 {
		t.Errorf("Bytes(BOS) = %q, want nothing", got)
	}
	if got := tok.Bytes(tok.IDs["<0xC3>"]); string(got) != "\xc3" {
		t.Errorf("Bytes(<0xC3>) = %q", got)
	}
	if got := tok.Bytes(tok.IDs[Space]); string(got) != " " {
		t.Errorf("Bytes(%q) = %q, want a space", Space, got)
	}
}

func pieces(t *Tokenizer, ids []int) (out []string) {
	for _, id := range ids {
		if id >= 0 && id < len(t.Pieces) {
			out = append(out, t.Pieces[id])
		}
	}
	return out
}
