# kvetch

Runs small Llama-style language models from GGUF files, in plain Go with no
dependencies. It works as a command-line tool and in the browser through WASM.

**Status:** working. F32, F16 and Q8_0 models generate text on the command line
and in the browser. See [DESIGN.md](DESIGN.md).

## Use

Needs Go 1.24 or newer.

    make model      # download stories260K (1.2 MB) into models/
    go run ./cmd/kvetch inspect models/stories260K.gguf
    make progress   # which parts are written, and which pass
    make run        # generate a story
    make serve      # the same model in a browser, at http://localhost:8080

## Correctness

Tests compare token ids, logits and greedy output with llama.cpp, using a tiny
random-weight model in `testdata/`. They need no downloads.

## Licence

[MIT](LICENSE). The models are downloaded separately and have their own licence.
