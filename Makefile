.PHONY: run run-local test clean

IMAGE_NAME ?= fixed-income-pricer

run:
	docker build -t $(IMAGE_NAME) .
	docker run --rm -v "$(CURDIR)/outputs:/app/outputs" $(IMAGE_NAME)

run-local:
	PYTHONPATH=src python -m fixed_income

test:
	PYTHONPATH=src pytest -v

clean:
	rm -rf outputs/*.json .pytest_cache src/**/__pycache__ tests/__pycache__
