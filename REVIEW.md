# Review, 27 Dec 2026

By a reader who did not build it. Faults 1 to 7 were reproduced first, and 1 to 6 have a test that failed before the fix. macOS, Python 3.13.15.

## Fixed

| | Finding | Reproduced with | Fix |
|---|---|---|---|
| 1 | A rate exactly at the limit counted as below it: 161 of 250 with `--min-recall 64.4` gave exit code 1 and `recall 64.4%, the limit is 64.4%`. The same comparison is wrong for 141 pairs of a count up to 2,000 and a limit with one decimal | `test_a_rate_that_is_the_limit_is_not_below_it` | Exact fractions of the limit as it is written |
| 2 | Time grew with the square of the number of tasks. Own cases may name a task each: 4,000 took 4.3 s, 20,000 took 34 s, and 100,000 are allowed | `test_many_tasks_take_no_longer_than_one` | Grouped in one pass; 4,000 take 0.04 s |
| 3 | When the tool was ended by SIGTERM (a cancelled CI job, `timeout`), the tested command and its children went on. SIGHUP (a closed terminal) had the same cause | `test_nothing_is_left_behind_when_it_is_ended` | Both end like Ctrl+C, exit code 143 and 129. With `nohup` SIGHUP stays ignored (by hand) |
| 4 | With no case answered the report still had a table `Characters` full of zeros, in JSON too | `test_no_characters_when_nothing_was_answered` | Left out |
| 5 | A checker whose module lacks a package: `my_checker: ModuleNotFoundError`, without saying which one | `test_finds_a_function_in_the_current_folder`, expected text changed | `my_checker needs the module torch, which is not installed` |
| 6 | The download was never closed by the code, and its address stood in the file twice | `test_reads_no_more_than_the_file_has`; the test had asked for the open download, it now asks that it is closed | Closed, one address |
| 7 | 50 MB of blank lines in a file of own cases took 543 MB of memory | By hand, no test | Read line by line, 92 MB. A line that is not UTF-8 is now named by its number; the expected text of one test changed |
| 8 | The advice at the best threshold named only `--split train`, which own cases refuse | Seen as a new user; `test_the_best_threshold_and_the_limits` | `Choose it on answers you do not report, such as --split train.` |
| 9 | Help: `--any-quality  every answer`, nothing on how a function is called or what a command gets | Seen as a new user | Said there |

Tests added for two lines that no test reached: no cases at all, and Ctrl+C while a module is loaded. SPEC.md says all of this.

## Checks of our own, as there is no held-back part

`_held/rag-test-kit/` does not exist, so these were written for the review and share no code with the package:

- All 14,289 labels: the text of the label is the text at its position. No id is there twice. 1,928 labels are "true, but not in the context", as SPEC.md says.
- Context and question of all 11,592 `qa` and `summary` answers stand word for word in the official prompt. For the 6,198 `data2txt` answers the prompt holds the data as Python prints it; ours is the same data as JSON.
- A random checker over the test split, counted character by character: 85,285 marked, 173,471 flagged, 6,242 shared; 943, 1,886 and 651 answers. The package gives the same.
- `python scripts/reference.py .ragtruth` gives `tests/key/expected.json` byte for byte.

These show that the counting is right. They are not a comparison with the authors' scoring script: that has still not been run, so the page must not claim the same figures.

## Looked at, nothing found

- Regular expressions and quotes: seven answers of 1,000,000 characters made to be slow, 0.5 s at most; 1,000 quotes that are not in such an answer, 2.1 s.
- Deep nesting and huge numbers in a file, a command's line and a web answer; a TLS greeting that drips (ends at the limit); endless `100 Continue`; a command that closes its output or stays after its answers.
- HTTPS by hand with a certificate made for it: a trusted one works, an untrusted one is refused.
- A checker that calls `sys.exit`, recurses without end, or returns odd objects: no answer, the test goes on.
- Nothing from the input is run or opened. No shell. No message with a text of a case, of a checker's exception or a key. `gitleaks` over the history: nothing.

## Known, not changed

- `--timeout` for a web address: looking up the name is not limited, and connecting has the limit for itself (for each address of a name), before the one for the answer starts.
- What a function writes past Python (a C library, a child process) goes to standard output and gets into the report.
- After `kill -9`, on Windows when the tool is ended from outside, or for a child that leaves the process group, the command is not ended by us.
- A rate just below a limit can print as the limit: `recall 60.0%, the limit is 60%`. The exit code is right; `--json` has the exact share.
- No sign of progress while a slow checker is asked about 2,675 cases; `--limit` gives a small run first.
- Exceptions of a function are shown by type only, on purpose.
- HTTPS has no automatic test: it would need a certificate in the repository.
- Not run: Linux, Windows, Python other than 3.13, the workflows, actionlint and zizmor (not installed here).
- README.md is still a placeholder; the page is the next step.

## As a new user

Built the package, installed the wheel in an empty folder and wrote a three-line function: `test --function my_checker:check --task qa` gave the full report in 0.9 s, with RAGTruth already on this computer. The download itself was not repeated. A command, `--baseline words` (the table in SPEC.md, number for number), `show`, own cases and wrong use worked too.

## Final numbers

| | Command | Result |
|---|---|---|
| All checks | `python scripts/check.py` | lint, types, tests, package, audit, mutation: ok |
| Tests | `python -m pytest` | 324 passed (317 before) |
| Coverage | `python -m coverage report` | 99% of lines and branches; not covered: Windows, races at the end of a command, a timeout while connecting, Ctrl+C on web requests (tested in a process of its own). `__main__.py` is left out of the count and tested the same way |
| Mutation of `core/` | `python scripts/mutation.py` | 977 of 977 changes broke a test (`core/ragtruth.py` is left out, a checksum covers it) |
| Package | `python scripts/package.py` | wheel 32,900 bytes, source archive 49,241 bytes, no dependencies |
| Known holes in the tools | `python scripts/check.py audit` | none |
