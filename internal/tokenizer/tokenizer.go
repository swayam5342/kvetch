// Package tokenizer turns text into token ids and back, using the
// SentencePiece-style vocabulary stored in Llama GGUF files.
package tokenizer

import (
	"fmt"
	"slices"
	"strings"

	"github.com/swayam5342/kvetch/internal/gguf"
)

// Kind is a token's type, using GGUF's numbering.
type Kind int32

const (
	Normal  Kind = 1
	Unknown Kind = 2
	Control Kind = 3 // <s>, </s>: never printed, never produced by Encode from text
	Byte    Kind = 6 // <0x00> to <0xFF>: one raw byte each
)

// Space is how vocabulary pieces spell a space: U+2581, three bytes in UTF-8.
const Space = "\u2581"

// Tokenizer holds the vocabulary. Loading is complete.
type Tokenizer struct {
	Pieces []string       // id -> piece
	Scores []float32      // id -> merge priority, higher merges first
	Kinds  []Kind         // id -> kind
	IDs    map[string]int // piece -> id
	BOS    int
	EOS    int
}

// New reads the vocabulary from f.
func New(f *gguf.File) (*Tokenizer, error) {
	if m, _ := f.String("tokenizer.ggml.model"); m != "llama" {
		return nil, fmt.Errorf("tokenizer: model is %q, only \"llama\" is supported", m)
	}
	pieces, _ := f.Strings("tokenizer.ggml.tokens")
	scores, _ := f.Floats("tokenizer.ggml.scores")
	kinds, _ := f.Int32s("tokenizer.ggml.token_type")
	if len(pieces) == 0 || len(scores) != len(pieces) || len(kinds) != len(pieces) {
		return nil, fmt.Errorf("tokenizer: %d tokens, %d scores, %d types", len(pieces), len(scores), len(kinds))
	}
	t := &Tokenizer{Pieces: pieces, Scores: scores, IDs: make(map[string]int, len(pieces)), BOS: 1, EOS: 2}
	for id, p := range pieces {
		t.Kinds = append(t.Kinds, Kind(kinds[id]))
		if _, dup := t.IDs[p]; !dup {
			t.IDs[p] = id
		}
	}
	if v, ok := f.Int("tokenizer.ggml.bos_token_id"); ok {
		t.BOS = v
	}
	if v, ok := f.Int("tokenizer.ggml.eos_token_id"); ok {
		t.EOS = v
	}
	if t.BOS >= len(pieces) || t.EOS >= len(pieces) {
		return nil, fmt.Errorf("tokenizer: BOS %d or EOS %d is outside the vocabulary", t.BOS, t.EOS)
	}
	return t, nil
}

// Encode returns the token ids for text, starting with BOS.
//
//  1. Empty text gives just BOS.
//  2. Put one space in front of the text, then replace every space with Space.
//  3. Split into single Unicode characters.
//  4. Repeat: of all adjacent pairs whose joined text is in IDs, merge the one
//     with the highest score. On a tie, take the leftmost. Stop when no pair
//     is in the vocabulary.
//  5. A piece that is still not in the vocabulary becomes one Byte token per
//     UTF-8 byte, for example "<0xC3>", "<0xA9>".
func (t *Tokenizer) Encode(text string) []int {
	ids := []int{t.BOS}
	if text == "" {
		return ids
	}
	pieces := strings.Split(strings.ReplaceAll(" "+text, " ", Space), "")
	for {
		best, bestScore := -1, float32(0)
		for i := range len(pieces) - 1 {
			id, ok := t.IDs[pieces[i]+pieces[i+1]]
			if !ok || t.Kinds[id] == Control {
				continue
			}
			if best < 0 || t.Scores[id] > bestScore {
				best, bestScore = i, t.Scores[id]
			}
		}
		if best < 0 {
			break
		}
		pieces[best] += pieces[best+1]
		pieces = slices.Delete(pieces, best+1, best+2)
	}
	for _, p := range pieces {
		if id, ok := t.IDs[p]; ok {
			ids = append(ids, id)
			continue
		}
		for _, b := range []byte(p) {
			ids = append(ids, t.IDs[fmt.Sprintf("<0x%02X>", b)])
		}
	}
	return ids
}

// Bytes returns the raw bytes that token id stands for: nothing for a Control
// token, one byte for a Byte token, and otherwise the piece with Space turned
// back into ' '.
//
// It returns bytes, not a string, because one character can be spread over
// several Byte tokens.
func (t *Tokenizer) Bytes(id int) []byte {
	switch t.Kinds[id] {
	case Control:
		return nil
	case Byte:
		var b byte
		fmt.Sscanf(t.Pieces[id], "<0x%02X>", &b)
		return []byte{b}
	}
	return []byte(strings.ReplaceAll(t.Pieces[id], Space, " "))
}

// Decode joins the bytes of ids and drops the one leading space that Encode
// added.
func (t *Tokenizer) Decode(ids []int) string {
	var b []byte
	for _, id := range ids {
		b = append(b, t.Bytes(id)...)
	}
	return strings.TrimPrefix(string(b), " ")
}
