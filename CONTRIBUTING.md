# Contributing to MLOps Template

Thanks for your interest in contributing! This project is a learning-oriented MLOps template, and contributions that improve clarity, add useful features, or fix bugs are welcome.

## Getting Started

1. Fork the repository
2. Clone your fork:
   ```bash
   git clone https://github.com/<your-username>/mlops-template.git
   cd mlops-template
   ```
3. Create a branch for your change:
   ```bash
   git checkout -b feat/your-feature
   ```
4. Set up the development environment:
   ```bash
   cp .env.example .env
   make setup
   ```

## Development

### Code Style

This project uses:
- **ruff** for linting
- **black** for formatting
- **bandit** for security checks
- **mypy** for type checking

Run checks locally before submitting:

```bash
ruff check .
black --check .
bandit -r services/
```

### Testing

Tests are in `tests/` and use pytest:

```bash
pip install -r tests/requirements.txt
pytest tests/unit -v --cov
```

All PRs should maintain or improve test coverage (target: 80%+).

### Commit Messages

Use [conventional commits](https://www.conventionalcommits.org/):

```
feat: add new feature
fix: resolve bug
docs: update documentation
test: add or update tests
refactor: restructure code without behavior change
chore: maintenance tasks
ci: CI/CD changes
perf: performance improvements
```

## Pull Requests

1. Keep PRs focused on a single change
2. Update documentation if your change affects usage
3. Add tests for new functionality
4. Ensure CI passes before requesting review
5. Write a clear PR description explaining what and why

## Reporting Issues

When opening an issue, please include:
- What you expected to happen
- What actually happened
- Steps to reproduce
- Environment details (OS, Docker version, Python version)

## Areas for Contribution

- Adding support for new model types
- Improving monitoring dashboards
- Adding data drift detection
- Kubernetes manifests
- Documentation improvements
- Additional test coverage

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
