# Contributing to WeightLab AI

Thank you for helping. This page explains how to make a change and send it.

## Code of Conduct

Be respectful. Discuss the work, not the person.

## How to Contribute

### 1. Fork & Clone

```bash
git clone https://github.com/your-username/WeightLabAI.git
cd WeightLabAI
git remote add upstream https://github.com/th3n3xtg3n3ration/WeightLabAI.git
```

### 2. Create Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

### 3. Install Development Dependencies

```bash
pip install -e ".[dev]"
pre-commit install
```

### 4. Make Changes

- Write clean, documented code
- Add tests for new functionality
- Update documentation as needed
- Follow the style guide (see below)

### 5. Run Tests

```bash
# All tests
pytest tests/ -v

# Specific module
pytest tests/test_core.py -v

# With coverage
pytest tests/ --cov=weightlab --cov-report=html
```

### 6. Run Linting & Type Checking

```bash
# Lint
ruff check weightlab/
ruff check tests/

# Format
black weightlab/
black tests/

# Type check
mypy weightlab/
```

### 7. Commit with Conventional Commits

```bash
git add .
git commit -m "feat: add new weight initialization method"
# or
git commit -m "fix: resolve NaN detection in integrity checker"
# or
git commit -m "docs: update CLI reference for merge command"
```

### 8. Push & Create PR

```bash
git push origin feature/your-feature-name
# Create PR on GitHub
```

## Commit Message Convention

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>[optional scope]: <description>

[optional body]

[optional footer(s)]
```

### Types

| Type | Description |
|------|-------------|
| `feat` | New feature |
| `fix` | Bug fix |
| `docs` | Documentation changes |
| `style` | Code style (formatting, etc.) |
| `refactor` | Code refactoring |
| `perf` | Performance improvement |
| `test` | Adding/updating tests |
| `chore` | Maintenance tasks |
| `build` | Build system changes |
| `ci` | CI/CD changes |

### Examples

```bash
feat(scanner): add entropy threshold parameter
fix(engine): resolve seed reproducibility issue
docs(cli): update generate command examples
refactor(merger): simplify SLERP implementation
test(core): add tests for INT8 dtype
perf(scanner): optimize duplicate detection
chore(deps): update transformers to 4.38.0
```

## Pull Request Guidelines

### PR Title
Follow conventional commits: `feat: add model merging visualization`

### PR Description Template

```markdown
## Description
Brief description of changes.

## Type
- [ ] Feature
- [ ] Bug Fix
- [ ] Documentation
- [ ] Refactor
- [ ] Performance
- [ ] Test

## Testing
- [ ] Unit tests pass
- [ ] Integration tests pass
- [ ] Manual testing done

## Checklist
- [ ] Code follows style guide
- [ ] Tests added/updated
- [ ] Documentation updated
- [ ] No breaking changes (or documented)
```

### Requirements

- All CI checks must pass
- At least 1 approval from maintainers
- No merge conflicts
- Squash commits if requested

## Code Style Guide

### Python Style

- **Formatter**: Black (line-length=100)
- **Linter**: Ruff
- **Type Hints**: Required for all public APIs
- **Docstrings**: Google style for all public classes/functions

```python
def function_name(param: Type) -> ReturnType:
    """Short description.

    Args:
        param: Description of param.

    Returns:
        Description of return value.

    Raises:
        ExceptionType: When this happens.
    """
    ...
```

### Naming Conventions

| Element | Convention |
|---------|------------|
| Modules | `snake_case` |
| Classes | `PascalCase` |
| Functions | `snake_case` |
| Constants | `UPPER_SNAKE_CASE` |
| Private | `_leading_underscore` |
| Type Variables | `TypeVar` |

### Imports

```python
# Standard library
import os
import json
from pathlib import Path

# Third party
import torch
import numpy as np
from transformers import AutoModel

# Local
from weightlab import TensorEngine
from weightlab.tensor_engine import TensorSpec
```

## Testing Standards

### Unit Tests

- Test each public method
- Cover edge cases (empty, None, invalid input)
- Use fixtures for common setup
- Mock external dependencies

```python
def test_function_name(engine):
    # Arrange
    spec = TensorSpec(...)
    
    # Act
    result = engine.create_tensor(spec)
    
    # Assert
    assert result.shape == expected_shape
```

### Integration Tests

- Mark with `@pytest.mark.integration`
- Test full pipelines
- Use real models when possible

### Test Coverage

- Target: >80% coverage
- Critical paths: >95% coverage

## Documentation Standards

### Module Documentation

Each module needs:
- Overview
- Key classes/functions
- Usage examples
- CLI reference (if applicable)

### API Reference

Auto-generated from docstrings. Keep docstrings current.

### Examples

- Runnable scripts in `examples/`
- Clear comments
- Expected outputs

## Release Process

### Versioning

We follow [Semantic Versioning](https://semver.org/):

- **MAJOR**: Breaking changes
- **MINOR**: New features (backward compatible)
- **PATCH**: Bug fixes (backward compatible)

### Release Checklist

1. Update `CHANGELOG.md`
2. Bump version in `pyproject.toml` and `weightlab/__init__.py`
3. Create release branch
4. Run full test suite
5. Push a `v*` tag. The release workflow builds the package and creates the GitHub release

The package is not published to PyPI: the name `weightlab` belongs to another
project there. Publishing needs a new name first.

## Getting Help

- **Issues**: GitHub Issues for bugs/features
- **Discussions**: GitHub Discussions for questions
- **Discord**: [WeightLab Community](https://discord.gg/weightlab)

## Recognition

Contributors are recognized in:
- Release notes
- Documentation

Thank you for contributing to WeightLab AI.