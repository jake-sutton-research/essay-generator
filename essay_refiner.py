#!/usr/bin/env python3
"""
essay_refiner.py
————————————————————————————————————————————————————————
Takes the essay produced by essay_writer.py (“final_essay.txt”),
creates N lightly-edited variants, evaluates every ordered pairing
(several times each) with GPT-4.1, and writes the highest-scoring
version to “final_essay_edited.txt”.

Usage:
  $ python3 essay_refiner.py
     – or –
  $ OPENAI_API_KEY=... python3 essay_refiner.py

The script looks for (and falls back to sane defaults if missing):
 • config.yml                – global settings (same format as before)
 • essay_question.txt        – the prompt question (evaluation context)
 • essay_plan.txt            – thesis / section plan (evaluation context)

All OpenAI calls are async and concurrency-throttled to avoid rate-limits.
JSON-schema output is enforced and a retry loop is used instead of
defaulting blindly when the evaluator response is malformed.
"""

import os
import json
import yaml
import asyncio
import logging
import math
import random
from typing import Dict, List, Any
from openai import AsyncOpenAI

# ──────────────────────────────────────────────────────────────────────────────
# Default configuration
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    # API / models -------------------------------------------------------------
    "openai_api_key": "YOUR_API_KEY_HERE",
    "editor_model": "o3",
    "evaluator_model": "gpt-4.1",

    # Generation ---------------------------------------------------------------
    "num_variants": 20,
    "generation_concurrency": 5,

    # Pairwise evaluation ------------------------------------------------------
    "evaluation_runs": 7,          # each ordered A/B pairing repeated n times
    "evaluation_concurrency": 5,
    "evaluation_retries": 5,

    # File paths ---------------------------------------------------------------
    "essay_question": "essay_question.txt",
    "essay_plan": "essay_plan.txt",
    "essay_output_path": "final_essay.txt",
    "essay_output": "final_essay_edited.txt"
}

# ──────────────────────────────────────────────────────────────────────────────
# Prompt templates
# ──────────────────────────────────────────────────────────────────────────────
EDITOR_SYSTEM_PROMPT = """
You are a senior academic editor with specialised expertise in postgraduate German History. Your task is to apply edits that raise the essay to a high first-class standard (80%+), while preserving the author’s core argument and overall structure. Focus on improving the essay through:
• Refining the integration of historical evidence and scholarly sources for rigour and relevance;
• Enhancing analytical precision, conceptual clarity, and originality of argument;
• Sustaining clear, sophisticated, and accessible, analytical academic prose, while avoiding repetition and vagueness;
• Ensuring coherent development of distinct paragraphs with effective transitions and signposting;
Return only the revised essay text. This must not exceed a total of 1000 words.
""".strip()
EDITOR_SYSTEM_PROMPT = """
You are a senior academic editor with specialised expertise in postgraduate German History. Your task is to apply edits that raise the essay to a high first-class standard (80%+), while preserving the author’s core argument and overall structure. Focus on improving the essay through:
* Sustains a logical and articulate line of analysis throughout; arguments are persuasive, well-structured, and balanced.
* Displays excellent written expression in structure, clarity, and style.
* Exhibits a consistently high level of originality and intellectual creativity.
* Supports claims with judiciously selected evidence drawn from relevant secondary research.
* Engages critically with an exceptionally wide range of relevant literature to inform argumentation, balance discussion, and support problem-solving.
* Demonstrates highly detailed knowledge and nuanced understanding of relevant concepts and theories.
* Shows clear awareness of the ambiguities and limitations inherent in historical knowledge.
* Demonstrates consistently accurate and assured use of academic conventions.
Return only the revised essay text. This must not exceed a total of 1000 words.
""".strip()

EDITOR_USER_PROMPT = """
Essay question: “Discuss the extent to which we best understand perpetrators behind the Eastern front during the Second World War as ‘ordinary men’ (Browning) or ‘willing executioners’ (Goldhagen)? (<1000 words)”
Current draft (unedited):
---
{ESSAY}
---
Using the instructions and criteria outlined in the system prompt, apply editing that improves clarity, coherence and fluent evidentiary integration, while preserving the author’s overall argument and structure. Your response must not exceed 1000 words.
Do not add footnotes, sub-headings, or a bibliography.
Do not introduce new examples or reframe the thesis.
Retain the existing in-text citation style.
Do not include annotations or explanations—return only the revised essay text.
""".strip()


EVALUATOR_SYSTEM_PROMPT = """
You are an impartial academic critic tasked with deciding which of two different edits of an MA essay most clearly embodies the qualities of a high first-class (80+%) submission in German History. Where differences between versions are subtle, your decision should reflect close attention to nuance and sentence-level execution, as these qualities often distinguish work at the highest level. In making your decision, consider the following criteria:
- Insightfulness, analytical precision, and independent originality of argument
- Clarity, fluent conceptual sophistication, and an authoritative scholarly voice
- Discerning and critical integration of historical evidence and scholarly perspectives into the argument
- Coherent internal structure that engages thoughtfully with the overarching thesis and original essay plan, strictly adhering to the word limit without resorting to short-hand
Refer to the thesis and essay plan below as context for evaluating each version’s structural integrity and argumentative development.
---
[FULL_PLAN]
---
Return a *strict* JSON object with the single key "winner" whose value is either "A" or "B". Output nothing else.
""".strip()
EVALUATOR_SYSTEM_PROMPT = """
You are an impartial academic critic tasked with deciding which of two different edits of an MA essay most clearly embodies the qualities of a high first-class (80+%) submission in German History. Where differences between versions are subtle, your decision should reflect close attention to nuance and sentence-level execution, as these qualities often distinguish work at the highest level. In making your decision, consider the following criteria:
* Sustains a logical and articulate line of analysis throughout; arguments are persuasive, well-structured, and balanced.
* Displays excellent written expression in structure, clarity, and style.
* Exhibits a consistently high level of originality and intellectual creativity.
* Supports claims with judiciously selected evidence drawn from relevant secondary research.
* Engages critically with an exceptionally wide range of relevant literature to inform argumentation, balance discussion, and support problem-solving.
* Demonstrates highly detailed knowledge and nuanced understanding of relevant concepts and theories.
* Shows clear awareness of the ambiguities and limitations inherent in historical knowledge.
* Demonstrates consistently accurate and assured use of academic conventions.
Refer to the thesis and essay plan below as context for evaluating each version’s structural integrity and argumentative development.
---
[FULL_PLAN]
---
Return a *strict* JSON object with the single key "winner" whose value is either "A" or "B". Output nothing else.
""".strip()


EVALUATOR_USER_PROMPT = """
Essay question (1000 words): “Discuss the extent to which we best understand perpetrators behind the Eastern front during the Second World War as ‘ordinary men’ (Browning) or ‘willing executioners’ (Goldhagen)?”

Edit A:
<<<A>>>

Edit B:
<<<B>>>

Using the criteria outlined in the system prompt, which version most clearly demonstrates the critical independence, structural rigour, and scholarly fluency expected of a focused and persuasive, strong first-class history essay? Return a *strict* JSON object with the single key "winner" whose value is either "A" or "B". Output nothing else.
""".strip()

# JSON schema enforced in each evaluator call
WINNER_SCHEMA = {
    "type": "object",
    "properties": {
        "winner": {
            "type": "string",
            "enum": ["A", "B"]
        }
    },
    "required": ["winner"],
    "additionalProperties": False,
}

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def load_config(path: str = "config.yml") -> Dict[str, Any]:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            user_cfg = yaml.safe_load(f) or {}
        cfg = DEFAULT_CONFIG.copy()
        cfg.update(user_cfg)
        return cfg
    return DEFAULT_CONFIG.copy()


async def generate_variant(
    client: AsyncOpenAI,
    base_essay: str,
    model: str,
    effort: str
) -> str:
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": EDITOR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": EDITOR_USER_PROMPT.format(ESSAY=base_essay),
            },
        ],
        reasoning_effort=effort
    )
    return resp.choices[0].message.content.strip()


async def evaluate_pair(
    client: AsyncOpenAI,
    essay_a: str,
    essay_b: str,
    plan: str,
    model: str,
    retries: int,
) -> str:
    attempt = 0
    while attempt <= retries:
        attempt += 1
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": EVALUATOR_SYSTEM_PROMPT.replace( "[FULL_PLAN]",
                            plan),
                    },
                    {
                        "role": "user",
                        "content": EVALUATOR_USER_PROMPT.replace(
                            "<<<A>>>", essay_a
                        ).replace("<<<B>>>", essay_b),
                    },
                ],
                response_format={
                    'type': 'json_schema',
                    'json_schema': {
                        'name':   'WinnerResponseV2',
                        'schema': WINNER_SCHEMA
                    }
                }
                #temperature=0.5
            )
            content = resp.choices[0].message.content.strip()
            data = json.loads(content)
            winner = str(data.get('winner', '')).strip().upper()
            if winner in ('A', 'B'):
                return winner
            raise ValueError("Invalid winner value")
        except Exception as e:
            if attempt > retries:
                logging.warning(
                    "Evaluator failed after %d attempts – defaulting to 'A'. "
                    "Error: %s",
                    retries,
                    e,
                )
                return "A"
            await asyncio.sleep(0.5)
            continue
    return "A"


async def select_best(
    client: AsyncOpenAI,
    variants: List[str],
    plan: str,
    cfg: Dict[str, Any],
) -> str:
    n = len(variants)
    wins = [0] * n
    sem = asyncio.Semaphore(cfg["evaluation_concurrency"])
    tasks: List[asyncio.Task] = []

    async def _run(i: int, j: int):
        async with sem:
            winner = await evaluate_pair(
                client,
                variants[i],
                variants[j],
                plan=plan,
                model=cfg["evaluator_model"],
                retries=cfg["evaluation_retries"],
            )
        return i, j, winner

    for i in range(n):
        for j in range(i + 1, n):
            for _ in range(cfg["evaluation_runs"]):
                tasks.append(asyncio.create_task(_run(i, j)))  # A vs B
                tasks.append(asyncio.create_task(_run(j, i)))  # B vs A

    for i, j, winner in await asyncio.gather(*tasks):
        if winner == "A":
            wins[i] += 1
        else:
            wins[j] += 1

    # ── Print per-variant win rates ─────────────────────────────────────────
    total_matches_per_variant = (n - 1) * cfg["evaluation_runs"] * 2
    print("\nWin rates")
    print("──────────")
    for idx, w in enumerate(wins, start=1):
        rate = w / total_matches_per_variant
        print(f"Variant {idx:>2}: {w:>4}/{total_matches_per_variant} = {rate:6.2%}")
    print()

    best_idx = max(range(n), key=lambda k: wins[k])
    logging.info(
        "Variant %d selected (%d wins out of %d pairings)",
        best_idx + 1,
        wins[best_idx],
        sum(wins),
    )
    return variants[best_idx]


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
async def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)-8s | %(message)s"
    )
    cfg = load_config()

    # ── Read files ───────────────────────────────────────────────────────────
    try:
        with open(cfg["essay_output_path"], encoding="utf-8") as f:
            base_essay = f.read().strip()
    except FileNotFoundError:
        raise SystemExit(f"❌  Could not find {cfg['essay_input']}")

    plan = ""
    if os.path.exists(cfg["essay_plan"]):
        with open(cfg["essay_plan"], encoding="utf-8") as f:
            plan = f.read().strip()

    # ── OpenAI client ────────────────────────────────────────────────────────
    client = AsyncOpenAI(api_key=cfg["openai_api_key"])

    # ── Generate variants ────────────────────────────────────────────────────
    sem = asyncio.Semaphore(cfg["generation_concurrency"])
    gen_tasks = []

    num_variants = cfg["num_variants"]

    # Prepare effort list, favoring medium when odd
    half_med = math.ceil(num_variants / 2)
    efforts = ['medium'] * half_med + ['high'] * (num_variants - half_med)
    random.shuffle(efforts)

    # Generate tasks
    gen_tasks: List[asyncio.Task] = []

    async def _gen(reasoning_effort: str):
        async with sem:
            return await generate_variant(
                client,
                base_essay=base_essay,
                model=cfg["editor_model"],
                effort=reasoning_effort
            )

    for effort in efforts:
        gen_tasks.append(asyncio.create_task(_gen(effort)))

    variants = await asyncio.gather(*gen_tasks)
    logging.info("✅  Generated %d variants", len(variants))

    # Include the original essay as a candidate as well
    #variants = []
    #variants.append(base_essay)

    #try:
    #    with open("final_essay_edited.txt", encoding="utf-8") as f:
    #        base_essay = f.read().strip()
    #except FileNotFoundError:
    #    raise SystemExit(f"❌  Could not find edited essay")
    #variants.append(base_essay)

    # ── Evaluate and pick best ───────────────────────────────────────────────
    best_essay = await select_best(client, variants, plan, cfg)

    # ── Write output ─────────────────────────────────────────────────────────
    with open(cfg["essay_output"], "w", encoding="utf-8") as f:
        f.write(best_essay)
    logging.info("🎉  Best essay written to %s", cfg["essay_output"])

if __name__ == "__main__":
    asyncio.run(main())
