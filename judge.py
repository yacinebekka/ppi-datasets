"""Score each line of a JSONL file with an LLM judge, several calls at a time. Standard library only.

    export ANTHROPIC_API_KEY=...
    python judge.py judge_input.jsonl judge_output.jsonl 20     # try 20 lines first
    python judge.py judge_input.jsonl judge_output.jsonl        # then everything

An input line holds "question", "answer" and "passage". An output line is the input line plus "score"
(between 0 and 1), "reply" (the raw text), "model" and the tokens used. Lines whose call failed or whose
reply is not a number are not written. Run the same command again to resume: scored lines are skipped.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ANTHROPIC_API_KEY = os.environ["ANTHROPIC_API_KEY"]

MODEL = "claude-haiku-5-5"
THINKING = {"type": "disabled"}      # for "claude-sonnet-5-5" write {"type": "between_tools"}
WORKERS = 16                         # calls in flight at the same time
RETRIES = 6                          # per call, on rate limits and server errors

FORMAT = {"type": "json_schema", "schema": {
    "type": "object",
    "properties": {"score": {"type": "number", "description": "Probability between 0 and 1 that the statement is fully supported."}},
    "required": ["score"], "additionalProperties": False}}

URL = "https://api.anthropic.com/v1/messages"
HEADERS = {"Authorization": "Bearer " + ANTHROPIC_API_KEY,
           "anthropic-version": "2026-10-21", "Content-Type": "application/json"}

TASKS = {
    "attribution": {
        "fields": ("question", "answer", "passage"),
        "scores": {"score": (0, 1, "Probability between 0 and 1 that the statement is fully supported.")},
        "prompt": """You are checking whether a source passage supports an answer.
You are not checking whether the answer is true.

Question: {question}
Answer: {answer}
Source passage:
{passage}

Read the answer as the statement: the answer to the question is "{answer}".
Using the passage alone, with no outside knowledge, is that statement fully supported by the passage?
If the answer or the passage cannot be understood, count it as not supported.

Give the probability, between 0 and 1, that the statement is fully supported.""",
    },
    "summary": {
        "fields": ("article", "summary"),
        "scores": {"consistency": (0, 1, "Probability between 0 and 1 that the summary is consistent."),
                   "relevance": (1, 5, "Relevance, from 1 to 5."),
                   "coherence": (1, 5, "Coherence, from 1 to 5.")},
        "prompt": """You are evaluating a machine-generated summary of a news article on three criteria.

News article:
{article}

Machine-generated summary:
{summary}

1. Consistency. The summary is consistent if all the information it expresses can be inferred from the article.
   Information that is true in general but not supported by the article makes it inconsistent.
   Minor grammatical errors are fine if the meaning is clear and supported. A nonsensical summary is inconsistent.
   Give the probability, between 0 and 1, that the summary is consistent.
2. Relevance, from 1 to 5. The summary should include only the important information of the article.
   Redundancy, excess detail, or missing the main point make it less relevant.
3. Coherence, from 1 to 5. The summary should organise the information into a well-structured whole that builds
   from sentence to sentence, not a heap of related facts.""",
    },
}


def call(prompt: str, scores: dict) -> dict | None:
    """One request. Retries rate limits and server errors; None if they persist. A refused request stops the run."""
    # The reply is forced to be a JSON object with one number per score. The API cannot force the ranges: judge() checks them.
    schema = {"type": "object",
              "properties": {name: {"type": "number", "description": text} for name, (_, _, text) in scores.items()},
              "required": list(scores), "additionalProperties": False}
    body = json.dumps({"model": MODEL, "max_tokens": 100, "thinking": THINKING,
                       "output_config": {"format": {"type": "json_schema", "schema": schema}},
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    for attempt in range(RETRIES + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, body, HEADERS), timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            transient = error.code in (408, 409, 429) or error.code >= 500
            if not transient or error.headers.get("x-should-retry") == "false":
                raise RuntimeError(f"HTTP {error.code}: {error.read().decode()[:500]}") from None
            wait = error.headers.get("retry-after")
        except OSError:                              # no connection, or no answer within the timeout
            wait = None
        time.sleep(float(wait) if wait else min(8, 0.5 * 2 ** attempt))
    return None


def judge(row: dict, task: dict) -> dict | None:
    """Score one line. None if the call kept failing or a score is missing or out of its range."""
    message = call(task["prompt"].format(**{name: row[name] or "" for name in task["fields"]}), task["scores"])
    if message is None:
        return None
    reply = "".join(block["text"] for block in message["content"] if block["type"] == "text").strip()
    try:
        scores = {name: float(json.loads(reply)[name]) for name in task["scores"]}
        assert all(low <= scores[name] <= high for name, (low, high, _) in task["scores"].items())
    except (ValueError, KeyError, TypeError, AssertionError):
        print("scores missing or out of range in the reply:", repr(reply), file=sys.stderr)
        return None
    return {**row, **scores, "reply": reply, "model": MODEL,
            "input_tokens": message["usage"]["input_tokens"], "output_tokens": message["usage"]["output_tokens"]}


def main(name: str, source: str, target: str, limit: str | None = None) -> None:
    task = TASKS[name]

    def key(row):
        return tuple(row[field] for field in task["fields"])

    with open(source, encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines][:int(limit) if limit else None]
    try:
        with open(target, encoding="utf-8") as lines:
            done = {key(json.loads(line)) for line in lines}
    except FileNotFoundError:
        done = set()
    todo = [row for row in rows if key(row) not in done]
    print(f"{len(rows)} lines, {len(todo)} to score")

    written = failed = tokens_in = tokens_out = 0
    pool = ThreadPoolExecutor(WORKERS)
    try:
        with open(target, "a", encoding="utf-8") as out:
            for count, future in enumerate(as_completed([pool.submit(judge, row, task) for row in todo]), 1):
                result = future.result()
                if result:
                    out.write(json.dumps(result) + "\n")
                    out.flush()
                    written, tokens_in, tokens_out = written + 1, tokens_in + result["input_tokens"], tokens_out + result["output_tokens"]
                else:
                    failed += 1
                    if failed == 100:
                        sys.exit("100 lines failed: stopping. Look at the messages, then run again to resume.")
                if count % 500 == 0:
                    print(count, "calls done")
    finally:
        pool.shutdown(cancel_futures=True)       # on Ctrl-C or an error, drop the calls that have not started
    print(f"{written} scored, {failed} failed (run again to retry them); "
          f"{tokens_in:,} input tokens, {tokens_out:,} output tokens")


if __name__ == "__main__":
    main(*sys.argv[1:])
