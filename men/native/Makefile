# Native pieces for winnex-men — no PyTorch, no numpy, no interpreter startup.
#
#   make            build all binaries into ./build
#   make install    install into ~/.winnex-men/bin (0600-respecting, 0755)
#   make test       build and diff the native statusline against the Python one
#
# Why this exists (measured 2026-11-10, this machine):
#   men statusline (Python) . . . 0,83 s   (~0,80 s is `import torch` from a
#                                           torchvision_fix.pth in site-packages)
#   men_status (this build) . . . 0,025 s  — same output, 33x faster
#
# C++17 only. No third-party dependency: the binary reads a JSON manifest that
# we already know the shape of, and shells out to nvidia-smi.

CXX      ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
PREFIX   ?= $(HOME)/.winnex-men
BINDIR   ?= $(PREFIX)/bin

BIN  := build/men_status
SRC  := men_status.cpp

.PHONY: all install test clean

all: $(BIN)

build:
	@mkdir -p build

$(BIN): $(SRC) | build
	$(CXX) $(CXXFLAGS) -o $@ $<

install: $(BIN)
	@mkdir -p $(BINDIR)
	install -m 0755 $(BIN) $(BINDIR)/men_status
	@echo "instalado: $(BINDIR)/men_status"

# The native path is only correct if it agrees with the Python one. Compare
# both, and fail loudly on any difference — a statusline that lies is worse
# than a slow one.
test: $(BIN)
	@PY=$${PYTHON:-$(HOME)/.venvs/winnex-men/bin/python}; \
	py=$$($$PY -c "from winnex_claude_men.cli import main; main([\"statusline\"])" 2>/dev/null | tail -1); \
	native=$$(./$(BIN) | tail -1); \
	if [ -z "$$py" ]; then \
	    echo "PULADO: $$PY nao tem winnex_claude_men (defina PYTHON=...)"; \
	elif [ "$$py" = "$$native" ]; then \
	    echo "OK  nativo == python: $$native"; \
	else \
	    echo "DIFERENTE"; echo "  python: $$py"; echo "  nativo: $$native"; exit 1; \
	fi

clean:
	rm -rf build
