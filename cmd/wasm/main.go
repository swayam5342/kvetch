//go:build js && wasm

// Command wasm exposes the engine to a Web Worker (web/worker.js).
package main

import (
	"syscall/js"

	"github.com/swayam5342/kvetch/internal/engine"
	"github.com/swayam5342/kvetch/internal/gguf"
)

var eng *engine.Engine

func bytesToJS(b []byte) js.Value {
	a := js.Global().Get("Uint8Array").New(len(b))
	js.CopyBytesToJS(a, b)
	return a
}

// kvetchLoad(Uint8Array) returns null, or an error message.
func load(_ js.Value, a []js.Value) any {
	b := make([]byte, a[0].Get("length").Int())
	js.CopyBytesToGo(b, a[0])
	f, err := gguf.Parse(b)
	if err == nil {
		eng, err = engine.New(f)
	}
	if err != nil {
		return err.Error()
	}
	return nil
}

// kvetchGenerate(prompt, {maxTokens, temperature, topK, topP, seed}, emit)
// calls emit(Uint8Array) for each token. It returns null, or an error message.
func generate(_ js.Value, a []js.Value) any {
	if eng == nil {
		return "no model is loaded"
	}
	o, emit := a[1], a[2]
	_, err := eng.Generate(a[0].String(), engine.Options{
		MaxTokens:   o.Get("maxTokens").Int(),
		Temperature: float32(o.Get("temperature").Float()),
		TopK:        o.Get("topK").Int(),
		TopP:        float32(o.Get("topP").Float()),
		Seed:        uint64(o.Get("seed").Int()),
	}, func(b []byte) bool {
		emit.Invoke(bytesToJS(b))
		return true
	})
	if err != nil {
		return err.Error()
	}
	return nil
}

func main() {
	js.Global().Set("kvetchLoad", js.FuncOf(load))
	js.Global().Set("kvetchGenerate", js.FuncOf(generate))
	select {} // stay alive for the callbacks
}
