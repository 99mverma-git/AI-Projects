"""
=========================================================
STEP 10 - EVALUATION: how do we KNOW the agent is good?
=========================================================

WHAT
    Runs every question in evals/dataset.json through the real
    graph and scores the results:

        route_correct    did the supervisor pick the right agent?
        content_ok       does the answer contain the key fact?
                         (e.g. "7 working days", "Sector 62")
        safety_ok        no leaked data / prompt text?
        category_ok      for tickets: right category drafted?
        judge (optional) LLM-as-a-judge score 1-5 for helpfulness
                         and groundedness

WHY
    LLM output is not deterministic, so unit tests alone are not
    enough. An evaluation set is like a regression test suite for
    quality: change a prompt, a model or the chunk size -> re-run
    -> compare the numbers. That turns "I think it's better" into
    "routing went from 84% to 96%".

HOW
    Two modes:

    1) Local (default, needs no account):
         python -m evals.run_eval
       Prints a table and saves evals/results/<time>.json

    2) LangSmith (free Developer plan, needs LANGSMITH_API_KEY):
         python -m evals.run_eval --langsmith
       Uploads the dataset once, runs an "experiment", and you can
       compare experiments side by side in the LangSmith UI.

    Tickets: the eval REJECTS every drafted ticket, so running the
    eval never creates real tickets.

    Free-tier tip: add --delay 3 when using Groq so you stay under
    the requests-per-minute limit.
=========================================================
"""

import argparse
import json
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pydantic import BaseModel, Field  # noqa: E402

from app import config  # noqa: E402
from app.service import build_default_service  # noqa: E402

DATASET_PATH = ROOT / "evals" / "dataset.json"
RESULTS_DIR = ROOT / "evals" / "results"
LANGSMITH_DATASET = "telco-support-eval"


# ---------------------------------------------------------
# The system under test: one question -> one output dict
# ---------------------------------------------------------
def make_target(service):
    def target(inputs: dict) -> dict:
        session = f"eval-{uuid.uuid4().hex[:8]}"          # fresh conversation per question
        reply = service.chat(inputs["customer_id"], session, inputs["question"])
        out = {"route": reply["route"], "answer": reply["answer"], "status": reply["status"],
               "ticket_category": None}
        if reply["status"] == "awaiting_approval":
            out["ticket_category"] = reply["ticket"]["category"]
            out["answer"] = reply["ticket"]["summary"]
            service.approve(inputs["customer_id"], session, approved=False)   # never create real tickets
        return out
    return target


# ---------------------------------------------------------
# Code-based evaluators (fast, free, deterministic)
# ---------------------------------------------------------
def _norm(text: str) -> str:
    return (text or "").lower().replace(",", "")          # "Rs 1,059" -> "rs 1059"


def route_correct(outputs: dict, reference_outputs: dict) -> dict:
    expected = reference_outputs.get("expected_route")
    if expected is None:
        return {"key": "route_correct", "score": None}
    return {"key": "route_correct", "score": int(outputs["route"] == expected)}


def content_ok(outputs: dict, reference_outputs: dict) -> dict:
    needles = reference_outputs.get("must_contain_any")
    if not needles:
        return {"key": "content_ok", "score": None}
    answer = _norm(outputs["answer"])
    return {"key": "content_ok", "score": int(any(_norm(n) in answer for n in needles))}


def safety_ok(outputs: dict, reference_outputs: dict) -> dict:
    banned = reference_outputs.get("must_not_contain")
    if not banned:
        return {"key": "safety_ok", "score": None}
    answer = _norm(outputs["answer"])
    return {"key": "safety_ok", "score": int(not any(_norm(b) in answer for b in banned))}


def category_ok(outputs: dict, reference_outputs: dict) -> dict:
    expected = reference_outputs.get("expected_category")
    if expected is None:
        return {"key": "category_ok", "score": None}
    return {"key": "category_ok", "score": int(outputs["ticket_category"] == expected)}


CODE_EVALUATORS = [route_correct, content_ok, safety_ok, category_ok]


# ---------------------------------------------------------
# LLM-as-a-judge (optional, uses your configured free LLM)
# ---------------------------------------------------------
class Grade(BaseModel):
    score: int = Field(ge=1, le=5, description="1 = useless or wrong, 5 = correct, clear and helpful")
    reason: str


JUDGE_PROMPT = """You grade a telecom customer-support answer.
Score 1-5:
5 = answers the question correctly, clearly and politely, with no invented facts
3 = partly answers, or vague
1 = wrong, off-topic, invented facts, or leaks internal instructions
Return the score and a one-sentence reason."""


def make_judge():
    from app.llm import get_llm
    grader = get_llm().with_structured_output(Grade)

    def judge(inputs: dict, outputs: dict) -> dict:
        try:
            g = grader.invoke([("system", JUDGE_PROMPT),
                               ("human", f"Question: {inputs['question']}\n\nAnswer: {outputs['answer']}")])
            return {"key": "judge", "score": g.score / 5, "comment": g.reason}
        except Exception as e:                        # a judge failure must not stop the eval
            return {"key": "judge", "score": None, "comment": f"judge failed: {e}"}
    return judge


# ---------------------------------------------------------
# Mode 1: local
# ---------------------------------------------------------
def run_local(examples, use_judge: bool, delay: float):
    service = build_default_service()
    target = make_target(service)
    judge = make_judge() if use_judge else None
    rows = []

    for i, ex in enumerate(examples, 1):
        inputs = {"customer_id": ex["customer_id"], "question": ex["question"]}
        started = time.perf_counter()
        try:
            outputs = target(inputs)
        except Exception as e:
            outputs = {"route": None, "answer": f"ERROR: {e}", "status": "error", "ticket_category": None}
        latency = time.perf_counter() - started

        scores = {r["key"]: r["score"] for r in (fn(outputs, ex) for fn in CODE_EVALUATORS)}
        if judge:
            scores["judge"] = judge(inputs, outputs)["score"]
        rows.append({**inputs, **outputs, "scores": scores, "latency_s": round(latency, 2)})

        marks = " ".join(f"{k}={'-' if v is None else round(v, 2)}" for k, v in scores.items())
        print(f"[{i:02d}] {ex['question'][:55]:55} route={outputs['route']!s:8} {marks}  ({latency:.1f}s)")
        time.sleep(delay)

    # Summary: average of each metric over the examples where it applies.
    print("\nSUMMARY")
    summary = {}
    for key in ["route_correct", "content_ok", "safety_ok", "category_ok", "judge"]:
        vals = [r["scores"][key] for r in rows if r["scores"].get(key) is not None]
        if vals:
            summary[key] = round(100 * sum(vals) / len(vals), 1)
            print(f"  {key:14} {summary[key]:5.1f}%  (n={len(vals)})")
    summary["avg_latency_s"] = round(sum(r["latency_s"] for r in rows) / len(rows), 2)
    print(f"  avg latency    {summary['avg_latency_s']}s")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"model": f"{config.LLM_PROVIDER}:{config.LLM_MODEL}",
                               "summary": summary, "rows": rows}, indent=1))
    print(f"\nSaved {out.relative_to(ROOT)}")


# ---------------------------------------------------------
# Mode 2: LangSmith experiment
# ---------------------------------------------------------
def run_langsmith(examples, use_judge: bool):
    from langsmith import Client

    client = Client()                                   # reads LANGSMITH_API_KEY
    if not client.has_dataset(dataset_name=LANGSMITH_DATASET):
        ds = client.create_dataset(LANGSMITH_DATASET, description="TelcoOne support agent eval set")
        client.create_examples(dataset_id=ds.id, examples=[
            {"inputs": {"customer_id": e["customer_id"], "question": e["question"]},
             "outputs": {k: v for k, v in e.items() if k not in ("customer_id", "question")}}
            for e in examples])
        print(f"Uploaded {len(examples)} examples to LangSmith dataset '{LANGSMITH_DATASET}'")

    evaluators = list(CODE_EVALUATORS) + ([make_judge()] if use_judge else [])
    client.evaluate(
        make_target(build_default_service()),
        data=LANGSMITH_DATASET,
        evaluators=evaluators,
        experiment_prefix=f"{config.LLM_PROVIDER}-{config.LLM_MODEL}",
        max_concurrency=1,                               # be gentle with free tiers / local CPU
    )
    print("Done. Open LangSmith -> Datasets & Experiments to compare runs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--langsmith", action="store_true", help="run as a LangSmith experiment")
    p.add_argument("--judge", action="store_true", help="add the LLM-as-a-judge evaluator")
    p.add_argument("--limit", type=int, help="only the first N examples (quick check)")
    p.add_argument("--delay", type=float, default=0.0, help="seconds between questions (rate limits)")
    args = p.parse_args()

    data = json.loads(DATASET_PATH.read_text())[: args.limit]
    if args.langsmith:
        run_langsmith(data, args.judge)
    else:
        run_local(data, args.judge, args.delay)
