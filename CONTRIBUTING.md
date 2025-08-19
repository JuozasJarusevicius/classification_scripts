# Contributing to Curriculum Learning Pipeline

We welcome contributions to the Curriculum Learning Pipeline! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork
3. Create a new branch for your feature or bug fix
4. Make your changes
5. Write tests for your changes
6. Ensure all tests pass
7. Submit a pull request

## Development Setup

1. Create a virtual environment:
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Code Style

We follow standard Python conventions:

- Use 4 spaces for indentation (no tabs)
- Follow PEP 8 style guide
- Use type hints where possible
- Write docstrings for all public classes and methods
- Keep lines under 88 characters (Black's default)

## Testing

All contributions should include appropriate tests:

- Unit tests for new functionality
- Integration tests for major components
- Ensure existing tests continue to pass

Run tests with:
```
pytest tests/ -v
```

## Pull Request Process

1. Ensure your code follows the style guidelines
2. Add tests for any new functionality
3. Update documentation as needed
4. Describe your changes in the pull request
5. Link any related issues
6. Request review from maintainers

## Reporting Issues

Please use the GitHub issue tracker to report bugs or suggest features:

1. Check if the issue already exists
2. Provide a clear description of the problem
3. Include steps to reproduce
4. Specify your environment (OS, Python version, etc.)

## Code of Conduct

Please be respectful and professional in all interactions. We are committed to providing a welcoming environment for all contributors.