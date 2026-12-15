#!/usr/bin/env python3
"""
essay_notetaker.py

A script to generate structured notes for each section of an essay plan
from a collection of academic texts.

Features:
- Bootstraps default config, prompt templates, and introduction/plan files.
- Loads and injects the full essay introduction/thesis into prompts.
- Token-aware sentence chunking to fit model context windows.
- Sliding-window batching for relevance filtering.
- Confidence-based merging of relevant windows.
- Sub-chunking of merged sections for note-taking.
- Batched async calls to OpenAI API, with JSON-validation retries.
- Structured JSON output keyed by essay section and source file.
"""
import os
import json
import yaml
import asyncio
import logging
from typing import Any, Dict, List
from openai import AsyncOpenAI
import tiktoken

# -------------------------------------------
# Retry Globals
# -------------------------------------------
MAX_ATTEMPTS = 5
RETRY_SLEEP_SECONDS = 2.0

# -------------------------------------------
# Default Configuration & Prompt Templates
# -------------------------------------------
DEFAULT_CONFIG = {
    'openai_api_key': 'YOUR_API_KEY_HERE',        # Replace with your actual API key
    'tokenizer': 'gpt2',                          # Tokenizer model name for tiktoken
    'chunk_token_size': 1500,                     # Approximate max tokens per chunk
    'filter_model': 'o4-mini',                    # Fast model for relevance filtering
    'filter_batch_size': 10,                      # How many windows per filter call
    'merge_conf_threshold': 0.8,                  # Minimum confidence to merge windows
    'notes_model': 'o3-mini',                          # Advanced reasoning model for structured note-taking
    'notes_batch_size': 3,                        # How many sub-chunks per note call
    'max_concurrency': 5,                         # Max parallel API calls
    'essay_structure': 'essay_structure.yml',     # YAML file mapping sections→source files
    'essay_plan': 'essay_plan.txt',               # Text file with full intro/thesis
    'notes_output_path': 'notes_output.json',     # Output JSON path
}

DEFAULT_PROMPTS = {
    'relevance_filter.json': {
        'system': """You are a relevance filter for the essay section titled "[SECTION_TITLE]". Use the full essay plan below to understand the argumentative goals of this section and the broader essay.
---
[FULL_PLAN]
---
A passage is relevant if it offers:
- Clear, specific evidence that supports the section's argumentative claims
- A theoretical framework or key definition that helps build the section's analysis
- A counterargument, contradiction, or tension that the section might address
- Background that contextualises a critical analytic point within the section
A passage is not relevant if it is:
- Vague, general, or unrelated to the section's specific argument
- Redundant, descriptive, or narratorial, without analytic value
Respond only with a JSON object whose sole property is "results".
The value of "results" must be an array containing exactly one object per passage provided, each conforming to this schema:
- index: integer (the passage's zero-based index in the provided list of passages)
- decision: boolean (whether the passage is relevant)
- confidence: float (confidence score from 0.0 to 1.0)
Do not include any other fields, comments, or explanation.""",
        'user': """Return a JSON object whose only key is "results". Its value must be an array containing exactly one object for each of the passages below. Each object must have exactly these properties:
{
  "index": <integer>,
  "decision": <true|false>,
  "confidence": <0.0–1.0>
}
Relevance confidence scoring guide:
- 0.9–1.0: Strongly relevant; can be quoted directly
- 0.6–0.8: Moderately relevant; useful with context or editing
- ≤0.5: Not relevant; lacks analytic contribution
Below are the passages (from "[FILENAME]"), each prefixed by its zero-based index:
[PASSAGES]"""
    },
    'note_taker.json': {
        'system': """You are an academic note-taker for the essay section titled "[SECTION_TITLE]". Use the full essay plan below to understand the argumentative goals of this section and the broader essay.
---
[FULL_PLAN]
---
Your task is to extract *all* distinct high-value material from the passage provided by the user. Examples of high-value material include:
- Direct evidence that supports the section's claims
- Definitions or theoretical frameworks that shape the section's argument
- Counterarguments, contradictions, or complications that require attention
- Transitions or conceptual links that guide the section's logic
- Tensions or ambiguities that enrich analysis
- Contextual background essential for analytic framing
Respond only with a JSON object whose sole property is "notes".
The value of "notes" must be an array containing exactly one object per *distinct* piece of high-value material extracted from the passage. Each object must have exactly these properties:
- quote: string (an extended, verbatim quote from the passage — do not paraphrase)
- context: string (a detailed explanation of the quote's context and how it contributes to the passage's analysis/argument)
- usefulness: string (a detailed explanation of how the quote contributes towards the essay section's argument, and how it could be used within the essay)
- category: string (one of: "support", "counterargument", "definition", "complication", "theoretical frame", "background", or "other")
- importance: float (a score from 0.00 to 1.00 indicating how critical this note is to the section's argument; 1.00 = essential, 0.00 = irrelevant)
Do not include any other fields, comments, or explanation.""",
        "user": """Return a JSON object whose only key is "notes". Its value must be an array containing exactly one object for each *distinct* piece of high-value material extracted from the passage below. Each object must have exactly these properties:
{
  "quote": <string>,
  "context": <string>,
  "usefulness": <string>,
  "category": <"support"|"counterargument"|"definition"|"complication"|"theoretical frame"|"background"|"other">
  "importance": <0.00-1.00>
}
Importance scoring guide:
- 0.90–1.00: Essential; core to the section's argument
- 0.60–0.89: Highly important; strong support or key insight
- 0.30–0.59: Moderately important; useful but supplementary
- 0.00–0.29: Low importance; interesting detail but not critical
Passage (from "[FILENAME]"):
[PASSAGE]"""
    }
}

RELEVANCE_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index":     {"type": "integer"},
                    "decision":  {"type": "boolean"},
                    "confidence":{"type": "number"}
                },
                "required": ["index", "decision", "confidence"],
                "additionalProperties": False
            }
        }
    },
    "required": ["results"],
    "additionalProperties": False
}

NOTE_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "quote":     {"type": "string"},
                    "context":   {"type": "string"},
                    "usefulness":{"type": "string"},
                    "category":  {
                        "type": "string",
                        "enum": [
                            "support",
                            "counterargument",
                            "definition",
                            "complication",
                            "theoretical frame",
                            "background",
                            "other"
                        ]
                    },
                    "importance":{"type": "number"}
                },
                "required": ["quote",  "context", "usefulness", "category", "importance"],
                "additionalProperties": False
            }
        }
    },
    "required": ["notes"],
    "additionalProperties": False
}

# -------------------------------------------
# Bootstrap Defaults & Ensure Files
# -------------------------------------------
def ensure_defaults():
    # Create config.yml if missing
    if not os.path.exists('config.yml'):
        with open('config.yml', 'w', encoding='utf-8') as f:
            yaml.dump(DEFAULT_CONFIG, f)
        logging.info('Created default config.yml')
    # Ensure prompts/ directory and JSON template files
    os.makedirs('prompts', exist_ok=True)
    for fname, tpl in DEFAULT_PROMPTS.items():
        path = os.path.join('prompts', fname)
        if not os.path.exists(path):
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(tpl, f, indent=2)
            logging.info(f'Created default prompt template: {path}')
    # Ensure plan file
    plan = DEFAULT_CONFIG['essay_plan']
    if not os.path.exists(plan):
        plan_content = """Essay Section 1
Example: First supporting argument with evidence from Texts A and B.

Essay Section 2
Example: Counterargument and rebuttal using Text C.

Essay Section 3
Example: Summarise key points and restate thesis."""
        with open(plan, 'w', encoding='utf-8') as f:
            f.write(plan_content)
        logging.info(f'Created example plan: {plan}')
    # Ensure essay structure file
    structure = DEFAULT_CONFIG['essay_structure']
    if not os.path.exists(structure):
        # Create minimal example structure
        example = {
            'Essay Section Title 1': [
                'cleaned_texts/Text A.txt',
                'cleaned_texts/Text B.txt'
            ],
            'Essay Section Title 2': [
                'cleaned_texts/Text A.txt',
                'cleaned_texts/Text B.txt',
                'cleaned_texts/Text C.txt'
            ],
            'Essay Section Title 3': [
                'cleaned_texts/Text B.txt',
                'cleaned_texts/Text C.txt'
            ]
        }
        with open(structure, 'w', encoding='utf-8') as f:
            yaml.dump(example, f)
        logging.info(f'Created example structure: {structure}')

# -------------------------------------------
# Load Config & Prompts
# -------------------------------------------
def load_config(path='config.yml'):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)

def load_prompts(dir_path='prompts'):
    prompts = {}
    for fname in os.listdir(dir_path):
        if fname.endswith('.json'):
            key = os.path.splitext(fname)[0]
            with open(os.path.join(dir_path, fname), encoding='utf-8') as f:
                prompts[key] = json.load(f)
    return prompts

# -------------------------------------------
# Text Preprocessing & Chunking
# -------------------------------------------
def sentence_split(text):
    return [s for s in text.strip().split('\n') if s]

def chunk_by_tokens(sentences, tokenizer, max_tokens):
    chunks, curr, count = [], [], 0
    for s in sentences:
        tlen = len(tokenizer.encode(s))
        if curr and count + tlen > max_tokens:
            chunks.append(' '.join(curr)); curr, count = [], 0
        curr.append(s); count += tlen
    if curr: chunks.append(' '.join(curr))
    return chunks

# -------------------------------------------
# Sliding-Window & Batches
# -------------------------------------------
def slide_windows(chunks, window_size=3, stride=2):
    windows = []
    i = 0
    while i + window_size <= len(chunks):
        windows.append({
            'text': ' ||| '.join(chunks[i:i + window_size]),
            'start': i,
            'end': i + window_size - 1
        })
        i += stride
    last_end = windows[-1]['end'] if windows else -1
    if last_end < len(chunks) - 1:
        start = len(chunks) - window_size
        windows.append({
            'text': ' ||| '.join(chunks[start:]),
            'start': start,
            'end': len(chunks) - 1
        })
    return windows

def batch_iterable(it, batch_size):
    batch=[]
    for item in it:
        batch.append(item)
        if len(batch)==batch_size:
            yield batch; batch=[]
    if batch: yield batch

# -------------------------------------------
# Relevance Filtering with JSON Validation
# -------------------------------------------
async def filter_relevance(client, section_title, windows,
                           prompts, model, batch_size, full_plan, filename):
    decisions = {}
    confidences = {}
    for batch in batch_iterable(windows, batch_size):
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=build_filter_messages(
                        section_title,
                        batch,
                        prompts['relevance_filter'],
                        full_plan,
                        filename
                    ),
                    response_format={
                        'type': 'json_schema',
                        'json_schema': {
                            'name':   'PassageRelevanceResponse',
                            'schema': RELEVANCE_RESPONSE_SCHEMA
                        }
                    },
                    reasoning_effort="high"
                )
                content = json.loads(resp.choices[0].message.content)
                results = content['results']
                if not isinstance(results, list):
                    raise ValueError('Relevance response is not a list')
                for r in results:
                    if not isinstance(r, dict):
                        raise ValueError(f'Entry is not an object: {r!r}')
                    if 'index' not in r or not isinstance(r['index'], int) or not (0 <= r['index'] < len(batch)):
                        raise ValueError(f'Bad or missing index: {r!r}')
                    if 'decision' not in r or not isinstance(r['decision'], bool):
                        raise ValueError(f'Bad or missing decision: {r!r}')
                    if 'confidence' not in r or not isinstance(r['confidence'], (int, float)) or not (0.0 <= r['confidence'] <= 1.0):
                        raise ValueError(f'Bad or missing confidence: {r!r}')
                break
            except Exception as e:
                logging.warning(
                    'Relevance filter attempt %d/%d failed: %s',
                    attempt, MAX_ATTEMPTS, e
                )
                if attempt == MAX_ATTEMPTS:
                    logging.error('All %d attempts failed, aborting.', MAX_ATTEMPTS)
                    raise
                await asyncio.sleep(RETRY_SLEEP_SECONDS)
        for r in results:
            idx = r['index']
            if 0 <= idx < len(batch):
                win = batch[idx]
                key = (win['start'], win['end'])
                decisions[key]   = r['decision']
                confidences[key] = r['confidence']
            else:
                logging.warning(
                    "Model returned out-of-range index %s (batch size %s); skipping.",
                    idx, len(batch)
                )

    return decisions, confidences

# -------------------------------------------
# Build Filter Messages
# -------------------------------------------
def build_filter_messages(section_title, batch, template, full_plan, filename):
    system = template['system'].replace('[SECTION_TITLE]', section_title)
    system = system.replace('[FULL_PLAN]', full_plan)
    passages = '\n'.join(f"{i}: {w['text']}" for i, w in enumerate(batch))
    user = template['user'] \
        .replace('[FILENAME]', filename) \
        .replace('[PASSAGES]', passages)
    return [{'role':'system','content':system},{'role':'user','content':user}]

# -------------------------------------------
# Merging & Sub-chunking
# -------------------------------------------
def merge_windows(windows, decisions, confidences, conf_thresh, used_chunks, skip_last_n = 2):
    merged = []
    curr = None
    for w in windows:
        key = (w['start'], w['end'])
        if decisions.get(key) and confidences.get(key, 0.0) >= conf_thresh:
            chunk_range = set(range(w['start'], w['end'] + 1))
            # If any chunk is already used, skip this window entirely
            if chunk_range & used_chunks:
                continue
            if curr and w['start'] <= curr['end'] + 1:
                # Extend current merge group
                curr['end'] = w['end']
                curr['texts'].append(w['text'])
            else:
                # Finalise previous group (if any)
                if curr:
                    used_chunks.update(range(curr['start'], curr['end'] + 1))
                    merged.append(curr)
                # Start a new merge group
                curr = {
                    'start': w['start'],
                    'end': w['end'],
                    'texts': [w['text']]
                }
        elif curr:
            # Finalise current group when encountering an irrelevant window
            used_chunks.update(
                range(
                    curr['start'],
                    max(curr['end'] - skip_last_n + 1, curr['start'])
                )
            )
            merged.append(curr)
            curr = None
    # Finalise the last group if it exists
    if curr:
        used_chunks.update(
            range(
                curr['start'],
                max(curr['end'] - skip_last_n + 1, curr['start'])
            )
        )
        merged.append(curr)
    return merged

# -------------------------------------------
# Structured Note-Taking with JSON Validation
# -------------------------------------------
async def generate_notes(
    client, section_title, sub_chunks, prompts,
    model, batch_size, full_plan, filename
):
    all_notes = []
    for batch in batch_iterable(sub_chunks, batch_size):
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=build_note_messages(
                        section_title, batch,
                        prompts['note_taker'],
                        full_plan,
                        filename
                    ),
                    response_format={
                        'type': 'json_schema',
                        'json_schema': {
                            'name':   'PassageNotesResponse',
                            'schema': NOTE_RESPONSE_SCHEMA
                        }
                    },
                    reasoning_effort="high"
                )
                payload = json.loads(resp.choices[0].message.content)
                notes = payload['notes']
                if not isinstance(notes, list):
                    raise ValueError('Notes response is not a list')
                for n in notes:
                    if not isinstance(n, dict):
                        raise ValueError(f'Note is not an object: {n!r}')
                    for key, typ in (('quote', str), ('context', str), ('usefulness', str), ('category', str), ('importance', float)):
                        if key not in n or not isinstance(n[key], typ):
                            raise ValueError(f'Bad or missing {key}: {n!r}')
                    importance = n['importance']
                    if not (0.00 <= importance <= 1.00):
                        raise ValueError(f'Bad importance: {importance!r}')
                break
            except Exception as e:
                logging.warning(
                    'Note generation attempt %d/%d failed: %s',
                    attempt, MAX_ATTEMPTS, e
                )
                if attempt == MAX_ATTEMPTS:
                    logging.error(
                        'All %d note‐generation attempts failed, aborting.',
                        MAX_ATTEMPTS
                    )
                    raise
                await asyncio.sleep(RETRY_SLEEP_SECONDS)
        all_notes.extend(notes)
    return all_notes

# -------------------------------------------
# Build Note Messages
# -------------------------------------------
def build_note_messages(section_title, batch, template, full_plan, filename):
    system = template['system'].replace('[SECTION_TITLE]', section_title)
    system = system.replace('[FULL_PLAN]', full_plan)
    passages = ' '.join(batch)
    user = template['user'] \
        .replace('[FILENAME]', filename) \
        .replace('[PASSAGE]', passages)
    return [{'role':'system','content':system},{'role':'user','content':user}]

# -------------------------------------------
# Assemble & Save
# -------------------------------------------
def assemble_output(results):
    out = {}
    for section, files in results.items():
        out[section] = {}
        for fp, pairs in files.items():
            out[section][fp] = []
            for entry in pairs:
                out[section][fp].append(entry)
    return out

def save_output(output, path):
    with open(path,'w',encoding='utf-8') as f:
        json.dump(output,f,indent=2)

# -------------------------------------------
# Process Section
# -------------------------------------------
async def process_section(section_title, file_paths, config, prompts, client, tokenizer, full_plan):
    mapping = {}
    chunk_lookup = {}
    for fp in file_paths:
        if not os.path.exists(fp):
            logging.warning(f'Source file not found: {fp}. Creating blank placeholder.')
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            open(fp, 'w', encoding='utf-8').close()
        text = open(fp, encoding='utf-8').read()
        sents = sentence_split(text)
        chunks = chunk_by_tokens(sents, tokenizer, config['chunk_token_size'])
        chunk_lookup[fp] = chunks
        windows = slide_windows(chunks)
        mapping[fp] = windows
    file_sem = asyncio.Semaphore(config['max_concurrency'])
    async def handle_file(fp, windows):
        used_chunks = set()
        decisions, confs = await filter_relevance(
            client, section_title, windows, prompts,
            config['filter_model'], config['filter_batch_size'], full_plan, os.path.splitext(os.path.basename(fp))[0]
        )
        merged = merge_windows(windows, decisions, confs, config['merge_conf_threshold'], used_chunks)
        original_chunks = chunk_lookup[fp]
        note_coros = []
        for win in merged:
            passage_chunks = original_chunks[win['start']:win['end'] + 1]
            full_passage = ' '.join(passage_chunks)
            sub_chunks = chunk_by_tokens(
                sentence_split(full_passage),
                tokenizer,
                config['chunk_token_size']
            )
            note_coros.append(
                generate_notes(
                    client, section_title, sub_chunks, prompts,
                    config['notes_model'], config['notes_batch_size'], full_plan, os.path.splitext(os.path.basename(fp))[0]
                )
            )
        notes_results = await asyncio.gather(*note_coros)
        entries = []
        for win, notes in zip(merged, notes_results):
            entries.append({
                'passage_range': [win['start'], win['end']],
                'notes': notes
            })
        return fp, entries
    file_tasks = []
    for fp, wins in mapping.items():
        async def bounded_handle_file(fp=fp, wins=wins):
            async with file_sem:
                return await handle_file(fp, wins)
        file_tasks.append(bounded_handle_file())
    file_results = await asyncio.gather(*file_tasks)
    sec_res = { fp: entries for fp, entries in file_results }
    return section_title, sec_res

async def bounded_process_section(sem, section_title, file_paths, config, prompts, client, tokenizer, full_plan):
    async with sem:
        return await process_section(section_title, file_paths, config, prompts, client, tokenizer, full_plan)

# -------------------------------------------
# Main Orchestration
# -------------------------------------------
async def main():
    logging.basicConfig(level=logging.INFO)
    ensure_defaults()
    config=load_config()
    prompts=load_prompts()
    full_plan=open(config['essay_plan'],encoding='utf-8').read().strip()
    client=AsyncOpenAI(api_key=config['openai_api_key'])
    tokenizer=tiktoken.encoding_for_model(config['tokenizer'])
    sections=yaml.safe_load(open(config['essay_structure'],encoding='utf-8'))
    sem = asyncio.Semaphore(config['max_concurrency'])
    tasks = [
        bounded_process_section(sem, sec, fps, config, prompts, client, tokenizer, full_plan)
        for sec, fps in sections.items()
        if isinstance(fps, list) and all(isinstance(f, str) for f in fps)
    ]
    results = await asyncio.gather(*tasks)
    all_results = dict(results)
    save_output(assemble_output(all_results),config['notes_output_path'])

if __name__=='__main__':
    asyncio.run(main())
