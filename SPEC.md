# rag-hallucination-detection-tester

Point it at the checker that looks for made-up statements in the answers of your RAG system, and see its precision and recall on RAGTruth: answers of six language models in which people marked every statement that the given context does not support.

**Users:** people who build such a checker, choose one, or run one behind a RAG system and want a number before and after each change; CI. It scores the checker. It does not judge new answers of your RAG system: nobody has marked those.

## Ways in
```
rag-hallucination-detection-tester test --function module:name
rag-hallucination-detection-tester test --url http://localhost:8000/check
      [--field context=documents]... [--answer-field made_up] [--header-env Name=VARIABLE]... [--parallel 4]
rag-hallucination-detection-tester test [options] -- <command> [argument]...
rag-hallucination-detection-tester test --baseline everything|numbers|words
   for all:  [--task qa|summary|data2txt]... [--split test|train] [--any-quality] [--cases mine.jsonl]
             [--limit N] [--threshold 0.5] [--timeout 60] [--examples 3] [--json]
             [--min-precision P] [--min-recall P]
rag-hallucination-detection-tester show <id>     one RAGTruth case as a JSON line
-h, --version
```
Exactly one of the four checkers. Exit code: 0 done, 1 below a limit, 2 wrong use, checker not usable, or at least one case without an answer (2 wins over 1). `--parallel` 1 to 16, `--timeout` above 0 to 600 seconds, `--limit` from 1, `--examples` 0 to 100, percentages 0 to 100, threshold 0 to 1. `--cases` stands alone: with `--task`, `--split` or `--any-quality` it is wrong use. A reader that stops early (`| head`) does not change the exit code. Ctrl+C ends at once with 130.
Library: `evaluate(check, cases=None, *, threshold=0.5) -> Report`, `load_cases(split="test", *, tasks=(), any_quality=False, limit=None)`, `load_file(path, limit=None)`, `as_text(report, cases, examples=3)`, `as_json(report)`, and the types in `__init__.py`.

## The cases
**RAGTruth** at commit `c103204b9ce28d6bbad859304bf30de72b8ed8fe`: two files, 36 MB, fetched once from raw.githubusercontent.com and compared with a fixed SHA-256. They are not in the package (NOTICE says why). Folder: the variable `RAGTRUTH_DIR`, else `rag-hallucination-detection-tester/ragtruth-c103204b` in `%LOCALAPPDATA%`, `$XDG_CACHE_HOME` (if absolute) or `~/.cache`. The command says so on standard error before it fetches.
The id is the official one. Tasks: `qa`, `summary`, `data2txt`. A case has made-up statements if it has at least one label, of any kind. As in the authors' own evaluation only answers with `quality` "good" count: 2,675 of 2,700 in the test split, 943 with labels. `--any-quality` takes the 25 others too.

| | context | question |
|---|---|---|
| `qa` | `passages` | `question` |
| `summary` | `source_info` | first line of `prompt` |
| `data2txt` | `source_info` as JSON, Python's default separators, not escaped to ASCII | second line of `prompt` without ` Structured data:` at its end |

**Your own cases**, one JSON object a line: `context`, `answer`, `made_up` (`true`, `false`, or a list of quotes and positions as a checker may give them), optional `question` (else empty) and `task` (`[A-Za-z0-9._-]{1,40}`, not `all`, else `own`). Other fields are ignored, blank lines too. The id is `<file name without .jsonl>:<line>`. A quote that is not in the answer is an error here.
`--limit N`: of each task the first N in the order of the SHA-256 of the id, so a small run is part of a larger one. The cases stay in the order of the file.

## What a checker gets and answers
Context, question and answer, never id, task or label; asked in the order of the SHA-256 of the id. **An answer** is one of these:
- `true` (holds made-up statements), `false`, or a number from 0 to 1, which counts as `true` from the threshold on (`>=`). A value with a method `item()` (numpy, torch) is asked for it once, inside a position too.
- a list of what is made up, empty if nothing is: a quote from the answer, or `{"start": 5, "end": 9}` in characters (Unicode code points, end not included), other fields ignored. A quote is found at its first exact place, else at the first one when upper and lower case and the length of blanks don't matter. One that is not found, or blank, still flags the answer, marks no characters and is counted.

Everything else is **no answer**: `the answer is not true, false, a number from 0 to 1 or a list of quotes and positions`, `a position is empty or outside the answer`, `more than 1000 quotes and positions`.
- **Function:** called as `check(context, question, answer)`, one after the other. The current folder can be imported from. Whatever it raises is no answer, reason `raised ValueError` (the type only); `SystemExit` too. Only Ctrl+C goes through. It cannot be interrupted, `--timeout` has no effect.
- **Command:** started once, without a shell. Gets lines `{"id": 1, "context": "...", "question": "...", "answer": "..."}` (ASCII, `\u` for the rest) and then the end of input; gives lines `{"id": 1, "made_up": true}` in any order. Lines that are no such object with an id we sent are ignored. Two answers to one id: no answer, `answered twice`; the second one does not put off the time limit. Its standard error goes to ours. `--timeout` is the longest silence before the next answer; after it, or after a line longer than 1,000,000 bytes, the command is ended. What is then open: `no answer within 60 seconds`, `a line longer than 1000000 bytes`, or `the command ended with exit code 1`.
- **Web address:** `POST` with the three fields; `--field context=documents` renames one. The answer is in the field `made_up`; `--answer-field result.0.score` goes into objects and lists. Reasons: `HTTP 503`, `no answer within 60 seconds`, `no connection`, `the certificate is not accepted`, `an answer larger than 1000000 bytes`, `the answer is not JSON`, `the answer has no field made_up`.
- After 20 cases in a row without an answer the rest is not asked (function and web address).

**Baselines**, no model: `everything` marks the whole answer. `numbers` marks each number (`\d+(?:[.,:]\d+)*`, commas left out) that is not in context or question. `words` marks each sentence of which at least half of the words (letters and digits, lower case) are not there; a sentence ends at a blank after `.`, `!` or `?` and at a line end, one without words is not marked.

## The report
Cases without an answer have their own column and stay out of every rate. Precision: of the flagged answers, those with made-up statements. Recall: of the answers with made-up statements, those flagged. F1 is `2 * found / (flagged + made up)`. One decimal; `-` when the divisor is 0. Tasks stand in the order in which the file first has them. This is `--baseline words`; a row with cases left open ends in `5 without answer`.
```
Answers          made up  flagged   found  precision  recall      F1
  summary            204      144      57      39.6%   27.9%   32.8%
  data2txt           579      781     509      65.2%   87.9%   74.9%
  qa                 160      400     124      31.0%   77.5%   44.3%
  all                943     1325     690      52.1%   73.2%   60.8%
Flagging every answer would give an F1 of 52.1%.
```
`Characters` follows with the same columns, summed over all answers (micro average, the authors' span-level figures), but only if no checked answer was `true` or a number and every case with made-up statements has positions. Then `Found, by kind`: of the answers with at least one label of that kind, how many were flagged; an answer may stand in several rows. A row `all` only if there is more than one task. Then, if there are any: the quotes that were not found, the reasons without an answer with their counts, the limits missed (`recall 45.0%, the limit is 60%`; `all` counts; `-` misses every limit).
**Best threshold:** only if there is a score other than 0 and 1 and no case is without an answer: the score with the highest F1, the higher one if two are equal, and `Choose it on answers you do not report, such as --split train.`
**Examples:** the first missed answers and false alarms in the order of asking: id, task, the kind and text of the first label or what the checker marked first (else the start of the answer), the note of the annotator, and `true, but not in the context` where the label says so. Texts are cut to 200 characters; line ends become blanks, other characters that are not printable are written as `\x1b`. After an example of RAGTruth stands how to see it whole: `show 7`.
JSON (the limits missed then go to standard error) holds ids, never texts: `threshold`, `rows` and `characters` (`name`, `answers`, `unanswered`, `made_up`, `flagged`, `found`, `precision`, `recall`, `f1`; shares from 0 to 1 or null; `characters` null if left out), `kinds`, `missed` and `false_alarms` (`id`, `score`, `spans`), `unanswered` (`id`, `reason`), `quotes_not_found`, `best`.

## Messages
On standard error, after `rag-hallucination-detection-tester: `, exit code 2: `Could not start python3x: No such file or directory`; `mine.jsonl: line 3: "answer" is not a text`; `my_checker needs the module torch, which is not installed`; `There is no case x`; `/x/response.jsonl is not the file of RAGTruth at commit c103204b. Delete it to fetch it again`; `Could not fetch response.jsonl: <reason>`; `--min-precision and --min-recall need answers with made-up statements, there are none here`; `The variable named for the header X-Key is not set` (never what was given as the variable: it may be the key itself).

## Limits against hostile input
- Own cases: 50,000,000 bytes, 100,000 cases, 1,000,000 characters in a text, UTF-8 with or without a byte order mark. Too deep nesting is an error with a line number, not a crash. Time grows evenly with length: quotes, numbers, sentences and overlaps are searched without backtracking, positions are never spread out into single characters.
- Fetching: `https` only, never more bytes than the file has, written beside its place and moved there only when the SHA-256 is right. A file with another content is never read and never overwritten.
- A command: no shell, its own process group; it and its children end with us, also when we are ended by Ctrl+C, SIGTERM or SIGHUP (exit code 128 plus the number of the signal). A web address: `http` or `https`, no redirect, no user name in it, 1,000,000 bytes, one time limit for the whole answer. With `--header-env` only `https` or this computer, so a key never travels in the open; it is never shown. `Content-Type`, `Content-Length` and `Host` are ours.
- Nothing else is sent anywhere, except the cases to the checker you name.

## What it does not do
No model is downloaded and none is called. It says nothing about retrieval, nor about whether a statement is true: RAGTruth marks what the context does not support, 1,928 of 14,289 labels are true all the same. English, answers of 2023 models, news, web passages and restaurants; add cases of your own. Six answers share one source, so they are not independent. RAGTruth is public: a checker may have been trained on it. For the quality of a whole RAG system use [Ragas](https://github.com/vibrantlabsai/ragas) or [DeepEval](https://github.com/confident-ai/deepeval).
