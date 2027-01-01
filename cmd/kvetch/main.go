// Command kvetch runs small Llama-style GGUF models on the CPU.
package main

import (
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/swayam5342/kvetch/internal/engine"
	"github.com/swayam5342/kvetch/internal/gguf"
	"github.com/swayam5342/kvetch/internal/todo"
	"github.com/swayam5342/kvetch/internal/tokenizer"
)

const usage = `usage:
  kvetch inspect  MODEL.gguf                show metadata and tensors
  kvetch tokenize MODEL.gguf TEXT           show how text is split into tokens
  kvetch run      [flags] MODEL.gguf PROMPT continue a prompt (kvetch run -h for flags)
`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	cmds := map[string]func([]string) error{"inspect": inspect, "tokenize": tokenize, "run": run}
	cmd, ok := cmds[os.Args[1]]
	if !ok {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	if err := cmd(os.Args[2:]); err != nil {
		fmt.Fprintln(os.Stderr, "kvetch:", err)
		os.Exit(1)
	}
}

func inspect(args []string) error {
	if len(args) != 1 {
		return fmt.Errorf("inspect takes one model file")
	}
	f, err := gguf.Open(args[0])
	if err != nil {
		return err
	}
	fmt.Printf("GGUF v%d, %d metadata entries, %d tensors\n\n", f.Version, len(f.Meta), len(f.Tensors))
	for _, kv := range f.Meta {
		// %q keeps control characters in an untrusted file off your terminal.
		fmt.Printf("  %-42q %s\n", kv.Key, short(kv.Value))
	}
	fmt.Println()
	for _, t := range f.Tensors {
		fmt.Printf("  %-32q %-6s %v\n", t.Name, t.Type, t.Dims)
	}
	return nil
}

func short(v any) string {
	switch v := v.(type) {
	case string:
		if r := []rune(v); len(r) > 60 {
			return fmt.Sprintf("%q...", string(r[:60]))
		}
		return fmt.Sprintf("%q", v)
	case []string:
		return fmt.Sprintf("%d strings %q...", len(v), v[:min(5, len(v))])
	case []float32:
		return fmt.Sprintf("%d floats %v...", len(v), v[:min(5, len(v))])
	case []int32:
		return fmt.Sprintf("%d ints %v...", len(v), v[:min(5, len(v))])
	case []any:
		return fmt.Sprintf("array of %d", len(v))
	}
	return fmt.Sprint(v)
}

func tokenize(args []string) (err error) {
	defer todo.Catch(&err)
	if len(args) != 2 {
		return fmt.Errorf("tokenize takes a model file and a text")
	}
	f, err := gguf.Open(args[0])
	if err != nil {
		return err
	}
	t, err := tokenizer.New(f)
	if err != nil {
		return err
	}
	for _, id := range t.Encode(args[1]) {
		fmt.Printf("%6d  %q\n", id, t.Pieces[id])
	}
	return nil
}

func run(args []string) error {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	n := fs.Int("n", 256, "most new tokens to generate")
	temp := fs.Float64("t", 0.8, "temperature, 0 for greedy")
	topK := fs.Int("top-k", 40, "keep the k likeliest tokens, 0 for all")
	topP := fs.Float64("top-p", 0.95, "keep the likeliest tokens that add up to p, 1 for all")
	seed := fs.Uint64("seed", 0, "random seed, 0 to pick one")
	fs.Parse(args)
	if fs.NArg() != 2 {
		return fmt.Errorf("run takes a model file and a prompt (flags go first)")
	}
	f, err := gguf.Open(fs.Arg(0))
	if err != nil {
		return err
	}
	e, err := engine.New(f)
	if err != nil {
		return err
	}
	if *seed == 0 {
		*seed = uint64(time.Now().UnixNano())
	}
	fmt.Print(fs.Arg(1))
	start := time.Now()
	st, err := e.Generate(fs.Arg(1), engine.Options{
		MaxTokens: *n, Temperature: float32(*temp), TopK: *topK, TopP: float32(*topP), Seed: *seed,
	}, func(b []byte) bool {
		_, err := os.Stdout.Write(b)
		return err == nil
	})
	fmt.Println()
	if err != nil {
		return err
	}
	s := time.Since(start).Seconds()
	total := st.Prompt + st.Generated
	fmt.Fprintf(os.Stderr, "\n%d prompt + %d new tokens in %.2fs (%.0f tok/s), seed %d\n",
		st.Prompt, st.Generated, s, float64(total)/s, *seed)
	return nil
}
