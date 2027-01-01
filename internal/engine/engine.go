// Package engine joins the tokenizer, model and sampler into a text generator.
// The command line and the browser both use it. It is complete.
package engine

import (
	"errors"

	"github.com/swayam5342/kvetch/internal/gguf"
	"github.com/swayam5342/kvetch/internal/model"
	"github.com/swayam5342/kvetch/internal/sample"
	"github.com/swayam5342/kvetch/internal/todo"
	"github.com/swayam5342/kvetch/internal/tokenizer"
)

// Engine is a loaded model with its tokenizer.
type Engine struct {
	Model     *model.Model
	Tokenizer *tokenizer.Tokenizer
}

// Options controls one generation.
type Options struct {
	MaxTokens   int // new tokens to generate at most
	Temperature float32
	TopK        int
	TopP        float32
	Seed        uint64
}

// Stats counts tokens.
type Stats struct{ Prompt, Generated int }

// New builds an Engine from a parsed file.
func New(f *gguf.File) (*Engine, error) {
	tok, err := tokenizer.New(f)
	if err != nil {
		return nil, err
	}
	m, err := model.Load(f)
	if err != nil {
		return nil, err
	}
	if m.Vocab != len(tok.Pieces) {
		return nil, errors.New("engine: the model and tokenizer disagree on vocabulary size")
	}
	return &Engine{m, tok}, nil
}

// Generate continues prompt. It calls emit with the bytes of each new token as
// it is chosen, and stops when emit returns false, at the end-of-text token,
// after MaxTokens, or when the context is full.
//
// One call may carry only part of a UTF-8 character.
func (e *Engine) Generate(prompt string, o Options, emit func([]byte) bool) (st Stats, err error) {
	defer todo.Catch(&err)
	ids := e.Tokenizer.Encode(prompt)
	st.Prompt = len(ids)
	if len(ids) == 0 {
		return st, errors.New("engine: the tokenizer returned no tokens")
	}
	if len(ids) >= e.Model.Context {
		return st, errors.New("engine: the prompt does not fit in the model's context")
	}
	s, err := e.Model.NewSession(min(e.Model.Context, len(ids)+max(o.MaxTokens, 0)))
	if err != nil {
		return st, err
	}
	last := len(ids) - 1
	for _, id := range ids[:last] {
		if err = s.Feed(id); err != nil {
			return st, err
		}
	}
	logits, err := s.Step(ids[last])
	if err != nil {
		return st, err
	}
	sm := sample.New(o.Temperature, o.TopK, o.TopP, o.Seed)
	for st.Generated < o.MaxTokens {
		id := sm.Next(logits)
		if id == e.Tokenizer.EOS {
			break
		}
		st.Generated++
		if !emit(e.Tokenizer.Bytes(id)) || st.Generated == o.MaxTokens || len(ids)+st.Generated >= e.Model.Context {
			break
		}
		if logits, err = s.Step(id); err != nil {
			return st, err
		}
	}
	return st, nil
}
