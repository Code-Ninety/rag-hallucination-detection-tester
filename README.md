# RAG hallucination detection tester

[![Tests](https://github.com/Code-Ninety/rag-hallucination-detection-tester/actions/workflows/ci.yml/badge.svg)](https://github.com/Code-Ninety/rag-hallucination-detection-tester/actions/workflows/ci.yml) [![Security](https://github.com/Code-Ninety/rag-hallucination-detection-tester/actions/workflows/security.yml/badge.svg)](https://github.com/Code-Ninety/rag-hallucination-detection-tester/actions/workflows/security.yml)

This tool tests the hallucination detection in your RAG system: it runs your checker on answers in which people marked every made-up statement, and reports precision, recall and the statements it missed.

It is for people who build such a checker, choose one, or already run one, and want the numbers before and after each change. The checker can be a Python function, a command in any language or a web address. You need Python 3.11 or newer. There are no other dependencies, no account and no model to download.

## Try it

Three simple rules come with the tool, so you can see a report before you connect your own checker:

```bash
pip install rag-hallucination-detection-tester
rag-hallucination-detection-tester test --baseline words
```

The first run fetches the test answers (36 MB) from the [RAGTruth](https://github.com/ParticleMedia/RAGTruth) repository and keeps them on your computer.

## Test your own checker

It gets the context, the question and the answer. It returns the parts of the answer that the context does not support, or only `True` or `False`, or a number from 0 to 1.

**A Python function.** Put this into `my_checker.py`, or call your model there. The example looks for numbers and names that are not in the context:

```python
import re


def check(context, question, answer):
    known = f"{context} {question}".lower()
    names_and_numbers = re.findall(r"\d+|(?<=[a-z,] )[A-Z]\w+", answer)
    return [word for word in names_and_numbers if word.lower() not in known]
```

```bash
rag-hallucination-detection-tester test --function my_checker:check --examples 1
```

```text
Answers          made up  flagged   found  precision  recall      F1
  summary            204      234      79      33.8%   38.7%   36.1%
  data2txt           579      526     388      73.8%   67.0%   70.2%
  qa                 160      189      78      41.3%   48.8%   44.7%
  all                943      949     545      57.4%   57.8%   57.6%
Flagging every answer would give an F1 of 52.1%.

Characters       made up  flagged   found  precision  recall      F1
  summary          17991     1476     347      23.5%    1.9%    3.6%
  data2txt         35959     6327     452       7.1%    1.3%    2.1%
  qa               31335     1220     523      42.9%    1.7%    3.2%
  all              85285     9023    1322      14.7%    1.6%    2.8%

Found, by kind
  Evident Conflict           266 of 459     58.0%
  Subtle Conflict              5 of 15      33.3%
  Evident Baseless Info      324 of 542     59.8%
  Subtle Baseless Info        96 of 141     68.1%

Missed, 1 of 398
  9940  data2txt  Evident Conflict
    "open Monday through Sunday from 7:00 AM to 20:00 PM."
    Note: EVIDENT CONFLICT: AIGC: open Monday through Sunday from 7:00 AM to 20:00 PM. Original: open from 7:00 am to 8 pm from Monday to Sunday except on Friday and Saturday which is until 9 pm.
False alarms, 1 of 404
  886  summary
    "800"
See one whole: rag-hallucination-detection-tester show 9940
```

How to read it:

- **Answers** counts whole answers. The checker flagged 949 of 2,675, and 545 of those hold a made-up statement, a precision of 57.4%. It missed 398 of the 943 answers with one, so the recall is 57.8%.
- The line under the table is what you would get by flagging everything. If your F1 is close to it, the checker adds little.
- **Characters** compares the exact places. It appears when the checker returns places or quotes. Here it is low, because the example marks single words and people marked whole phrases.
- **Missed** and **False alarms** show real cases with the note of the person who marked them. `show 9940` prints one in full.

If the checker returns numbers, an answer is flagged from 0.5 on, or from your own `--threshold`. The report then also names the threshold with the best F1.

**A web address.** It gets `{"context": "...", "question": "...", "answer": "..."}` by POST and answers `{"made_up": true}`, or a number or a list of quotes in the same field. Other field names are possible, and a key is read from an environment variable:

```bash
rag-hallucination-detection-tester test --url http://localhost:8000/check
rag-hallucination-detection-tester test --url http://localhost:8000/check \
  --field context=documents --answer-field result.score --header-env Authorization=CHECKER_TOKEN
```

**A command.** It is started once and reads one JSON line for each answer. For each it prints a line such as `{"id": 1, "made_up": true}`.

```bash
rag-hallucination-detection-tester test -- python checker_command.py
```

With the function above, `checker_command.py` is:

```python
import json
import sys

from my_checker import check

for line in sys.stdin:
    case = json.loads(line)
    made_up = check(case["context"], case["question"], case["answer"])
    print(json.dumps({"id": case["id"], "made_up": made_up}), flush=True)
```

If your checker calls a paid model, start with `--limit 20`, which takes 20 answers of each task. Cases that get no usable answer are counted apart, with the reason.

## Three rules to compare with

They need no model and no key. On the 2,675 test answers:

| `--baseline` | What it flags | Precision | Recall | F1 |
| :--- | :--- | ---: | ---: | ---: |
| `everything` | Every answer | 35.3% | 100.0% | 52.1% |
| `numbers` | Numbers that are not in the context or question | 51.5% | 42.9% | 46.8% |
| `words` | Sentences in which at least half of the words are new | 52.1% | 73.2% | 60.8% |

A checker that needs a model is only worth its cost if it does better than these.

## Use it in CI

```bash
rag-hallucination-detection-tester test --function my_checker:check --min-precision 55 --min-recall 60
```

The exit code is 0 when both limits are met, 1 when one is missed, and 2 when the checker could not be used or a case got no answer. The example ends with 1, because its recall is 57.8%. `--json` prints the report as JSON, with the id of every wrong case.

## Add answers from your own system

Write one JSON object on each line of a file. `made_up` is `true`, `false` or a list of quotes from the answer:

```json
{"context": "The shop opens at 8.", "question": "When does it open?", "answer": "It opens at 9.", "made_up": ["at 9"]}
{"context": "The shop opens at 8.", "question": "When does it open?", "answer": "It opens at 8.", "made_up": false}
```

```bash
rag-hallucination-detection-tester test --function my_checker:check --cases mine.jsonl
```

You mark these answers yourself: the tool needs to know what is made up in them before it can score the checker.

## The test answers

RAGTruth holds 17,790 answers that six language models wrote from a given context. The test part has 2,700. As in the authors' own evaluation, 25 of them are left out: 24 in which the model wrongly refused to answer and one that is cut off. `--any-quality` brings them back.

| `--task` | Answers | With made-up statements | The model was asked to |
| :--- | ---: | ---: | :--- |
| `summary` | 900 | 204 | Sum up a news article |
| `data2txt` | 900 | 579 | Describe a business from its data |
| `qa` | 875 | 160 | Answer a question from three passages |

`--split train` uses 14,942 other answers. Choose your threshold there, not on the test part.

## What it does not do

- It does not find made-up statements itself. The three rules are only there to compare with. [LettuceDetect](https://github.com/KRLabsOrg/LettuceDetect) is one open-source checker you could test.
- It does not measure retrieval or the whole RAG system. [Ragas](https://github.com/vibrantlabsai/ragas) and [DeepEval](https://github.com/confident-ai/deepeval) do.
- It does not say whether a statement is true, only whether the context supports it. 1,928 of the 14,289 marked statements are true all the same.
- The answers are in English and come from models of 2023. The topics are news, web passages and local businesses. Results on your own documents can differ, so add cases of your own.
- RAGTruth is public, so a checker may have been trained on it and look better than it is.
- We have not measured well-known checkers with it, so there is no ranking here.

## How we checked it

```bash
git clone https://github.com/Code-Ninety/rag-hallucination-detection-tester.git
cd rag-hallucination-detection-tester
python3 -m venv .venv   # python3 has to be 3.11 or newer
.venv/bin/pip install --require-hashes -r requirements-dev.txt
.venv/bin/pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m pytest tests/test_ragtruth.py
```

```text
.....................                                                    [100%]
21 passed in 9.91s
```

These tests compare the data with the counts that the authors of RAGTruth publish: 17,790 answers and 14,289 marked statements, task by task. They also compare the results of five checkers with a second count, a separate script of ours that shares no code with the tool. We have not compared the results with the authors' own scoring script.

Machines check every change, and [anyone can read the runs](https://github.com/Code-Ninety/rag-hallucination-detection-tester/actions):

- More than 300 tests, on Linux and Windows with Python 3.11 to 3.15, on macOS with the oldest and the newest of them. They cover 99% of the lines and branches.
- 977 small faults, put into the core one at a time to test the tests. They noticed all 977.
- CodeQL, a search for secrets in the whole history, and an audit of the tools for known holes.

The numbers are those of version 0.1.0. `.venv/bin/python scripts/check.py` repeats the tests, the faults and the audit on your computer.

## How it works

It gives your checker the answers one by one, in a mixed order, and never the id, the task or the marks. Then it compares what was flagged with what people marked. An answer counts as made up if it has at least one mark. The cases go only to the checker you name.

It also works as a Python library:

```python
from my_checker import check
from rag_hallucination_detection_tester import evaluate

report = evaluate(check)
for row in report.rows:
    print(row.name, row.rates.precision, row.rates.recall)
```

## Help and licence

[Issues](https://github.com/Code-Ninety/rag-hallucination-detection-tester/issues) | [Changelog](https://github.com/Code-Ninety/rag-hallucination-detection-tester/blob/main/CHANGELOG.md) | [Contributing](https://github.com/Code-Ninety/rag-hallucination-detection-tester/blob/main/CONTRIBUTING.md) | [Security](https://github.com/Code-Ninety/rag-hallucination-detection-tester/blob/main/SECURITY.md)

The code is under the [MIT licence](https://github.com/Code-Ninety/rag-hallucination-detection-tester/blob/main/LICENSE). RAGTruth is under the MIT licence too, but the texts inside it come from MS MARCO, which Microsoft limits to non-commercial research, from the Yelp Open Dataset and from news sites. That is why they are fetched and not in the package. Check that your use fits; [NOTICE](https://github.com/Code-Ninety/rag-hallucination-detection-tester/blob/main/NOTICE) has the details. With `--cases` nothing is fetched. The authors of RAGTruth are not connected with this tool.

Maintained by [Code Ninety, RAG development](https://codeninety.com/services/rag-development-services)
