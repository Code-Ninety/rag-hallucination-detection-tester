# Changelog

## [0.1.0] - 2026-12-27

First version.

- Tests a checker of RAG answers on RAGTruth: 2,675 answers of the test part, or 14,942 of the training part.
- The checker can be a Python function, a command or a web address. It answers true, false, a number from 0 to 1, or the places it holds to be made up.
- Reports precision, recall and F1 for each task, for whole answers and for characters, with examples of missed answers and false alarms.
- Names the threshold with the best F1 when a checker answers with numbers.
- Three rules to compare with that need no model and no key.
- Reads files of your own, and has limits and exit codes for CI.
- Text or JSON, and a library for Python with type information.
