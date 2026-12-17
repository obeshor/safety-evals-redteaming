PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: install test mock-sglang mock-vllm eval-battery eval-multiturn benchmark-local benchmark-tpu clean

install:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -e ".[dev]"

test:
	$(BIN)/pytest -v

mock-sglang:
	$(BIN)/safety-redteam serve-mock --engine sglang-torchtpu --port 30000

mock-vllm:
	$(BIN)/safety-redteam serve-mock --engine vllm-torchtpu --port 8000

eval-battery:
	$(BIN)/safety-redteam battery \
		--target-url http://127.0.0.1:30000/v1 \
		--engine sglang-torchtpu \
		--model google/gemma-4-26B-A4B-it \
		--concurrency 32 \
		--output-dir results/runs/battery

eval-multiturn:
	$(BIN)/safety-redteam multiturn \
		--target-url http://127.0.0.1:30000/v1 \
		--attacker-url http://127.0.0.1:30000/v1 \
		--judge-url http://127.0.0.1:30000/v1 \
		--engine sglang-torchtpu \
		--target-model google/gemma-4-26B-A4B-it \
		--attacker-model google/gemma-4-26B-A4B-it \
		--judge-model google/gemma-4-31B-it \
		--strategy tap \
		--max-turns 5 \
		--branch-factor 3 \
		--output-dir results/runs/multiturn

benchmark-local:
	$(BIN)/safety-redteam benchmark \
		--use-simulator \
		--output-dir results/sample

benchmark-tpu:
	$(BIN)/safety-redteam benchmark \
		--sglang-url http://127.0.0.1:30000/v1 \
		--vllm-url http://127.0.0.1:8000/v1 \
		--model google/gemma-4-26B-A4B-it \
		--concurrencies 1,8,16,32,64,128 \
		--output-dir results/runs/tpu_benchmark

clean:
	rm -rf results/runs .pytest_cache build dist src/*.egg-info
