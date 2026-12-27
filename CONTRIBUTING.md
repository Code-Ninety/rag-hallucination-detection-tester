# Contributing

A wrong answer is the most useful report: open an issue with the smallest input that shows it.

To change the code you need Python 3.11 or newer.

```sh
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps --no-build-isolation -e .
python scripts/check.py                           # every check; name one to run it alone
```

`mutation` changes the core on purpose: a test has to fail each time. It does not run on Windows.

- The first test run fetches RAGTruth (36 MB) into `.ragtruth/`; set `RAGTRUTH_DIR` if you have it.
- Write the test first and see it fail.
- `core/` works on text alone: no files, no network, no environment, no dependencies.
- Pull requests are small and do one thing. CI has to pass.
