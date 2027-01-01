MODEL_URL = https://huggingface.co/ggml-org/models/resolve/main/tinyllamas
MODEL ?= models/stories260K.gguf
PYTHON = python3

# The recipes need a POSIX shell. Plain `bash` on Windows is WSL, so name Git Bash.
ifeq ($(OS),Windows_NT)
SHELL := C:/Program Files/Git/bin/bash.exe
# python3 on Windows is often the Microsoft Store placeholder.
PYTHON = python
endif

.PHONY: test progress model model-15m run bench fuzz web serve

test:
	go vet ./...
	go test ./...

# One line per test: PASS, FAIL, or SKIP for parts you have not written yet.
progress:
	@go test ./... -v 2>/dev/null | grep -E '^--- ' | sed -E 's/ \([0-9.]+s\)//' | sort -k3 | uniq

model: models/stories260K.gguf
model-15m: models/stories15M-q8_0.gguf
models/%.gguf:
	curl -fL --retry 5 --retry-all-errors --connect-timeout 10 --create-dirs -o $@.part $(MODEL_URL)/$*.gguf
	mv $@.part $@

run:
	go run ./cmd/kvetch run $(MODEL) "Once upon a time"

bench:
	go test ./internal/nn ./internal/model -run '^$$' -bench .

fuzz:
	go test ./internal/gguf -run '^$$' -fuzz FuzzParse -fuzztime 30s

web:
	GOOS=js GOARCH=wasm go build -ldflags='-s -w' -o web/kvetch.wasm ./cmd/wasm
	cp "$$(go env GOROOT)/lib/wasm/wasm_exec.js" web/
	@if [ -f $(MODEL) ]; then cp $(MODEL) web/model.gguf; else echo "no $(MODEL) yet: run make model"; fi

serve: web
	$(PYTHON) -m http.server -d web 8080
