PY ?= python3

.PHONY: install test clean

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m unittest discover -s tests -v

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
