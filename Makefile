.PHONY: test bench run

test:
	pytest -v

bench:
	python -m src.main

run: test bench
