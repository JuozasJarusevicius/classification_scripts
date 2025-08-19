# Makefile for development tasks

.PHONY: help install test lint format clean

help:
	@echo "Available commands:"
	@echo "  install    Install dependencies"
	@echo "  test       Run tests"
	@echo "  lint       Run linting"
	@echo "  format     Format code"
	@echo "  clean      Clean cache files"

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v --cov=curriculum_pipeline --cov-report=html

lint:
	flake8 curriculum_pipeline.py
	mypy curriculum_pipeline.py --ignore-missing-imports

format:
	black curriculum_pipeline.py tests/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache
	rm -rf .coverage
	rm -rf htmlcov