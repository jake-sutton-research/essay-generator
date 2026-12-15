#!/usr/bin/env python3
"""
Compose full essay sections using filtered notes and stored prompts.
Key features:

• For every section, generate ten alternative drafts in parallel.
• Evaluate all ordered pairings of drafts (five times each) with GPT-4.1,
  requesting a structured JSON response conforming to a schema.
• Use a retry loop (default 3) when the evaluator response cannot be
  parsed instead of blindly defaulting to “A”.
• The essay thesis / detailed plan is now injected into the evaluator
  prompt so fidelity can be judged explicitly.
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

# -------------------------------------------
# Default configuration
# -------------------------------------------
DEFAULT_CONFIG = {
    'openai_api_key': 'YOUR_API_KEY_HERE',
    'tokenizer': 'gpt2',
    'chunk_token_size': 1500,
    'filter_model': 'gpt-4.1',
    'filter_batch_size': 10,
    'merge_conf_threshold': 0.6,
    'notes_model': 'o3',
    'notes_batch_size': 3,
    'max_concurrency': 5,
    'essay_structure': 'essay_structure.yml',
    'essay_plan': 'essay_plan.txt',
    'essay_intro': 'essay_intro.txt',
    'notes_output_path': 'notes_output.json',
    'essay_question': 'essay_question.txt',
    'essay_model': 'gpt-4.1',
    'essay_output_path': 'final_essay.txt',
    'importance_threshold': 0.6,
    'top_notes_per_text': 20,

    # --- VARIANT GENERATION / EVALUATION ---
    'num_variants': 10,                # drafts per section
    'generation_concurrency': 5,       # simultaneous variant generations
    'evaluation_runs': 2,              # repetitions per ordered pairing
    'evaluator_model': 'gpt-4.1',
    'evaluation_concurrency': 5,       # simultaneous evaluation calls
    'evaluation_retries': 3            # retries if evaluator response fails
}

# -------------------------------------------
# Default Prompt Templates
# -------------------------------------------
DEFAULT_WRITER_PROMPTS = {
    # === Draft-generation prompt ===
    'essay_writer.json': {
        'system': """
You are a senior lecturer and researcher teaching the module Aspects of Twentieth-Century German History.
You are drafting a 1,000-word model essay in response to the question: “[ESSAY_QUESTION]” This essay will serve as an exemplary piece of historical writing, supporting students in developing analytical rigour, critical independence, and advanced academic skills in historical interpretation.
Refer to the thesis and plan below to maintain the essay’s argumentative trajectory and structural coherence.
---
[FULL_PLAN]
---
When the user specifies a section to write and provides any relevant notes, your task is to compose that section to the highest scholarly standard, demonstrating originality, conceptual clarity, historical insight, and a strict adherence to section’s word limit.
You should synthesise any provided notes with the section plan, integrating secondary sources only. Engage critically with historians’ arguments, briefly indicating their relevance to the analysis. Prioritise clarity, flow, and precision, avoiding overcompression while sustaining interpretive depth.
*Strictly observe the word limit for each section* whie avoiding writing in short-hand. Your writing must be continuous, fluent academic prose, with only the section title at the top. Do not include subheadings or a bibliography. Use in-text citations with author surnames only.
""",
        'user': """
[ESSAY_SO_FAR]
Your task is to write the section, “[SECTION]”, strictly adhering to the section’s specified word limit.
[NOTES]
"""
    },

    # === Evaluation prompt (structured output required) ===
    'essay_evaluator.json': {
        'system': """
You are an impartial academic critic tasked with selecting the version of a history essay section that most clearly exemplifies the independence, rigour, and intellectual maturity characteristic of first-class historical writing. In making your decision, consider the following criteria:
- Insightfulness, analytical precision, and originality of historical argument
- Discerning and critical integration of relevant secondary sources into the analysis
- Clarity, conceptual sophistication, and an authoritative scholarly voice
- Coherent internal structure that supports the section plan’s argumentative development and sustains the essay’s overarching historical thesis *while remaining within the section’s specified word limit*
Refer to the thesis and essay plan below as context for evaluating each version’s structural integrity and interpretive progression.
---
[FULL_PLAN]
---
Return a *strict* JSON object with the single key "winner" whose value is either "A" or "B". Output nothing else.
""",
        'user': """
Section title: “[SECTION]”

Candidate A:
<<<A>>>

Candidate B:
<<<B>>>

Using the criteria outlined in the system prompt and the essay plan as reference, which version most clearly demonstrates the analytical sharpness, structural rigour, and historical fluency expected of a high-performing academic essay section? Respond only with a JSON object as described in the system prompt.
"""
    }
}

# -------------------------------------------
# JSON-schema for evaluator structured output
# -------------------------------------------
WINNER_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "winner": {
            "type": "string",
            "enum": ["A", "B"]
        }
    },
    "required": ["winner"],
    "additionalProperties": False
}

# -------------------------------------------
# Prompt utilities
# -------------------------------------------
def ensure_writer_prompts(dir_path: str = 'prompts') -> None:
    """Create prompt files from defaults if missing."""
    os.makedirs(dir_path, exist_ok=True)
    for fname, tpl in DEFAULT_WRITER_PROMPTS.items():
        path = os.path.join(dir_path, fname)
        if not os.path.exists(path):
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(tpl, f, indent=2)
            logging.info(f"Created prompt template: %s", path)


def load_config(path: str = 'config.yml') -> Dict[str, Any]:
    """Load YAML configuration or return defaults if not found."""
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return yaml.safe_load(f)
    return DEFAULT_CONFIG


def load_prompts(dir_path: str = 'prompts') -> Dict[str, Dict[str, str]]:
    """Load all JSON prompt templates from a directory."""
    prompts: Dict[str, Dict[str, str]] = {}
    if not os.path.isdir(dir_path):
        return prompts
    for fname in os.listdir(dir_path):
        if fname.endswith('.json'):
            key = fname[:-5]
            with open(os.path.join(dir_path, fname), encoding='utf-8') as f:
                prompts[key] = json.load(f)
    return prompts


# In-memory store for loaded prompts
PROMPTS: Dict[str, Dict[str, str]] = {}

# -------------------------------------------
# Notes processing
# -------------------------------------------
def flatten_notes(notes_data: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Flatten nested notes into mapping of filepath to its note entries."""
    flat: Dict[str, List[Dict[str, Any]]] = {}
    for files in notes_data.values():
        for fp, entries in files.items():
            flat.setdefault(fp, [])
            for entry in entries:
                flat[fp].extend(entry.get('notes', []))
    return flat


def filter_notes(notes: List[Dict[str, Any]], threshold: float, top_n: int) -> List[Dict[str, Any]]:
    """Keep notes above importance threshold, return top_n sorted by importance."""
    eligible = [n for n in notes if n.get('importance', 0) > threshold]
    return sorted(eligible, key=lambda n: n['importance'], reverse=True)[:top_n]

# -------------------------------------------
# Evaluation helpers
# -------------------------------------------
async def _evaluate_pair(
    client: AsyncOpenAI,
    section_title: str,
    text_a: str,
    text_b: str,
    model: str,
    retries: int,
    plan: str
) -> str:
    """
    Ask the evaluator model to choose between text A and text B.
    Returns 'A' or 'B'. Retries up to `retries` times on parsing
    problems before defaulting to 'A'.
    """
    template = PROMPTS.get('essay_evaluator', {})
    system_msg = template['system'].strip().replace('[FULL_PLAN]', plan)
    user_msg = template['user'].strip() \
        .replace('[SECTION]', section_title) \
        .replace('<<<A>>>', text_a) \
        .replace('<<<B>>>', text_b)

    attempt = 0
    while attempt <= retries:
        attempt += 1
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {'role': 'system', 'content': system_msg},
                    {'role': 'user',   'content': user_msg}
                ],
                response_format={
                    'type': 'json_schema',
                    'json_schema': {
                        'name':   'BestDraftEssaySection',
                       'schema': WINNER_RESPONSE_SCHEMA
                    }
                },
                temperature=0.25
            )
            content = resp.choices[0].message.content.strip()
            data = json.loads(content)
            winner = str(data.get('winner', '')).strip().upper()
            if winner in ('A', 'B'):
                return winner
            raise ValueError("Invalid winner value")
        except Exception as e:
            if attempt > retries:
                logging.warning("Evaluator parsing failed after %d attempts "
                                "for section '%s': %s – defaulting to 'A'",
                                retries, section_title, e)
                return 'A'
            await asyncio.sleep(0.5)  # brief back-off before retry
    return 'A'  # should not reach here

async def _select_best_version(
    client: AsyncOpenAI,
    section_title: str,
    versions: List[str],
    model: str,
    runs: int,
    concurrency: int,
    retries: int,
    plan: str
) -> str:
    """
    Evaluate every ordered pairing of the supplied versions `runs`
    times and return the version with the most wins.
    """
    n = len(versions)
    semaphore = asyncio.Semaphore(concurrency)
    tasks: List[asyncio.Task] = []

    async def _task(i: int, j: int) -> tuple[int, int, str]:
        text_a, text_b = versions[i], versions[j]
        async with semaphore:
            winner = await _evaluate_pair(
                client, section_title, text_a, text_b, model, retries, plan
            )
        return i, j, winner

    # Schedule evaluations for every ordered pair.
    for i in range(n):
        for j in range(i + 1, n):
            for _ in range(runs):
                tasks.append(asyncio.create_task(_task(i, j)))
            for _ in range(runs):
                tasks.append(asyncio.create_task(_task(j, i)))

    results = await asyncio.gather(*tasks)

    wins = [0] * n
    for i, j, winner in results:
        if winner == 'A':
            wins[i] += 1
        elif winner == 'B':
            wins[j] += 1

    best_idx = max(range(n), key=lambda k: wins[k])
    logging.info("Section “%s”: version %d chosen with %d wins",
                 section_title, best_idx + 1, wins[best_idx])
    return versions[best_idx]

# -------------------------------------------
# Section composition
# -------------------------------------------
async def compose_section(
    client: AsyncOpenAI,
    question: str,
    plan: str,
    intro: str,
    section: str,
    section_notes: Dict[str, List[Dict[str, Any]]],
    essay_so_far: str,
    config: Dict[str, Any]
) -> str:
    """
    Generate `num_variants` alternative drafts for the given section,
    run exhaustive pairwise evaluations, and return the winning draft.
    Variant generation is executed in parallel, limited by
    `generation_concurrency` to avoid hitting rate limits.
    """
    writer_tpl = PROMPTS.get('essay_writer')
    system_msg = writer_tpl['system'].strip().replace('[FULL_PLAN]', plan)

    # Build notes block once
    notes_parts = []
    for fp, notes in section_notes.items():
        source_name = os.path.splitext(os.path.basename(fp))[0]
        for note in notes:
            quote = note.get('quote', '').strip()
            context = note.get('context', '').strip()
            usefulness = note.get('usefulness', '').strip()
            category = note.get('category', '').strip()
            importance = note.get('importance', 0)

            entry = (
                f"- From *{source_name}*:\n"
                f"  “{quote}”\n"
                f"  → {context}\n"
                f"  Usefulness: {usefulness}\n"
                f"  Category: {category} | Importance: {importance:.2f}"
            )
            notes_parts.append(entry)
    notes_block = '\n'.join(notes_parts)
    if notes_block != '': notes_block = 'Draw directly on the following notes to develop your analysis, integrating relevant examples and critical perspectives where appropriate. When citing historians, briefly indicate how their arguments support your interpretation:\n' + notes_block

    if essay_so_far != '':
        essay_so_far = 'Here is the essay so far:\n---\n' + essay_so_far + '\n---\n'
    
    base_user_msg = writer_tpl['user'].replace('[ESSAY_QUESTION]', question) \
        .replace('[ESSAY_SO_FAR]', essay_so_far) \
        .replace('[SECTION]', section) \
        .replace('[NOTES]', notes_block) \
        .strip()

    # ----- Generate variants ------------------------------------------------
    # Number of variants and setup
    num_variants = config.get('num_variants', 10)
    generation_model = config['essay_model']
    sem = asyncio.Semaphore(config.get('generation_concurrency', 5))

    # Prepare effort list, favoring medium when odd
    half_med = math.ceil(num_variants / 2)
    efforts = ['medium'] * half_med + ['high'] * (num_variants - half_med)
    random.shuffle(efforts)

    # Generate tasks
    gen_tasks: List[asyncio.Task] = []

    async def _generate_variant() -> str:
        effort = efforts.pop()
        async with sem:
            resp = await client.chat.completions.create(
                model=generation_model,
                messages=[
                    {'role': 'system', 'content': system_msg},
                    {'role': 'user',   'content': base_user_msg}
                ],
                reasoning_effort=effort
            )
        return resp.choices[0].message.content.strip()

    for _ in range(num_variants):
        gen_tasks.append(asyncio.create_task(_generate_variant()))

    variants = await asyncio.gather(*gen_tasks)
    logging.info("Generated %d variants for section '%s'", num_variants, section)

    # ----- Evaluate and select best variant ---------------------------------
    best = await _select_best_version(
        client=client,
        section_title=section,
        versions=variants,
        model=config.get('evaluator_model', generation_model),
        runs=config.get('evaluation_runs', 1),
        concurrency=config.get('evaluation_concurrency', 5),
        retries=config.get('evaluation_retries', 3),
        plan=plan
    )
    return best

# -------------------------------------------
# Main orchestration
# -------------------------------------------
async def main() -> None:
    """Load config, prepare prompts and notes, then compose full essay."""
    logging.basicConfig(level=logging.INFO)

    ensure_writer_prompts()
    config = load_config()
    global PROMPTS
    PROMPTS = load_prompts()

    # Read inputs
    with open(config['essay_question'], encoding='utf-8') as f:
        question = f.read().strip()
    with open(config['essay_plan'], encoding='utf-8') as f:
        plan = f.read().strip()

    intro = ''
    intro_path = config.get('essay_intro')
    if intro_path and os.path.exists(intro_path):
        with open(intro_path, encoding='utf-8') as f:
            intro = f.read().strip()

    structure = yaml.safe_load(open(config['essay_structure'], encoding='utf-8'))
    notes_data = json.load(open(config['notes_output_path'], encoding='utf-8'))

    # Process notes
    flat = flatten_notes(notes_data)
    filtered = {
        fp: filter_notes(notes, config['importance_threshold'], config['top_notes_per_text'])
        for fp, notes in flat.items()
    }

    client = AsyncOpenAI(api_key=config['openai_api_key'])
    essay_parts: List[str] = [intro] if intro else []
    cumulative_text = intro

    # Compose each section
    for section, files in structure.items():
        section_notes = {fp: filtered.get(fp, []) for fp in files}
        logging.info("Composing section: %s", section)
        draft = await compose_section(
            client, question, plan, intro, section,
            section_notes, cumulative_text, config
        )
        essay_parts.append(draft)
        cumulative_text = '\n\n'.join(essay_parts)

    # Write final essay
    output_path = config['essay_output_path']
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n\n'.join(essay_parts))
    print(f"Final essay written to {output_path}")

if __name__ == '__main__':
    asyncio.run(main())
