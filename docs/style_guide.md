# METEOR coding style notes

These short notes summarize patterns observed in the Python package and tests, plus the project configuration. Existing code is not completely uniform; follow the surrounding module when a convention differs, and avoid unrelated reformatting.

## Python

- Use descriptive `snake_case` for functions, methods, variables and modules, `PascalCase` for classes, and uppercase for constants. Preserve established scientific names and public APIs where relevant.
- Format with Black and sort imports with isort's Black profile. The configured isort line length is 88; group standard-library, third-party and local imports separately. Project configuration is in [`pyproject.toml`](../pyproject.toml).
- Use NumPy-style docstrings for public functions and classes: summarize the purpose and document relevant parameters, returns, attributes and errors. Include units, array dimensions and coordinate meanings for scientific data where useful.
- Type annotations are mixed across the codebase. Follow nearby code and add clear annotations where they help, without requiring a wholesale typing rewrite. The project supports Python 3.10 and later.
- Prefer clear validation and informative exceptions for invalid inputs. Use NumPy, pandas and xarray operations and named dimensions or coordinates where appropriate; keep data alignment and units explicit.
- Keep functions focused and comments useful for scientific assumptions or non-obvious decisions. Existing code uses both logging and optional verbose output; follow the owning module's established approach.
- If possible avoid non-top level imports
- Try to reuse existing functionality rather than reimplementing
- No use of classes that don't have an actual function (i.e. the self adds real value in methods and properties that are available in the scope), i.e. no tests that have Class definitions that function mainly to separate different groups of tests for the same part of the code.

## Tests and checks

- Add pytest tests under [`tests/unit`](../tests/unit/) or [`tests/integration`](../tests/integration/) as appropriate. Reuse fixtures and helpers; exercise both successful behavior and meaningful error cases.
- Use `pytest.raises` for exceptions and NumPy, pandas or xarray testing utilities where they make scientific comparisons clearer. Use mocks for isolated behavior and real dependencies when verifying their integration is important.
- The [`Makefile`](../Makefile) lists the project's formatting, lint, security and test checks. It reports individual check failures in its output, so inspect the output rather than relying solely on the aggregate target's exit status.