# Evidence-Grounded Multi-Stage Academic Text Generation

A multi-stage natural language generation system designed to produce structured academic essays through thesis-conditioned evidence extraction, analytical note generation, comparative candidate selection, and iterative document refinement.

## Overview

This project explores how large language models can be used to support academic essay writing while maintaining a connection between generated arguments and supplied source material.

Rather than generating an entire essay in a single pass, the system separates the writing process into several stages. It first identifies relevant evidence from source documents, organises that evidence into structured analytical notes, generates and evaluates alternative section drafts, and finally refines the completed essay.

The system was developed to investigate whether a staged approach to generation and evaluation could produce coherent, evidence-grounded academic writing.

## Key Results

Five essays generated using the system were assessed by professors at a leading university.

| Assessment measure | Result |
|---|---|
| Essays assessed | 5 |
| Essays scoring 80–90 | 5 |
| Subject areas | History, Film Studies |
| Assessment method | Blind examination |
| Assessors | University professors |
| Assessment criteria | Standard undergraduate criteria |

All five essays received marks between 80 and 90. The assessment was conducted blind: assessors were unaware of the essays' generation method. They were marked according to the university's standard undergraduate assessment criteria.

These results represent a small practical evaluation rather than a controlled comparative study. Further investigation would be required to establish generalisability and isolate the contribution of individual system components.

## Research Question

Can a multi-stage language generation pipeline improve the quality and evidential grounding of academic essays by combining structured source analysis, thesis-conditioned generation, comparative evaluation, and iterative refinement?

The project investigates three related ideas:

- **Evidence-grounded generation:** Can source material be transformed into structured analytical notes that remain relevant to a specific essay question and thesis?
- **Comparative candidate selection:** Can generating and evaluating multiple candidate passages produce stronger sections than relying on a single generation?
- **Iterative refinement:** Can a completed essay be improved through repeated comparative evaluation of alternative revisions?

## System Architecture

The system consists of three principal stages:

1. Evidence extraction and analytical note generation.
2. Section-by-section essay generation.
3. Whole-document refinement.

```text
Source Documents + Essay Question + Thesis
                  |
                  v
       essay_notetaker.py
                  |
                  v
       Thesis-Conditioned
        Evidence Extraction
                  |
                  v
       Structured Analytical
               Notes
                  |
                  v
        essay_writer.py
                  |
                  v
       Multi-Candidate Section
             Generation
                  |
                  v
       Comparative Evaluation
                  |
                  v
          Draft Essay
                  |
                  v
        essay_refiner.py
                  |
                  v
       Iterative Document
             Refinement
                  |
                  v
            Final Essay
```

### 1. Thesis-Conditioned Evidence Extraction

**Implementation:** `essay_notetaker.py`

The first stage processes supplied source documents and identifies material relevant to the essay's central argument.

Rather than treating source documents as collections of information to summarise indiscriminately, the system evaluates passages in relation to the essay question, thesis, and intended argumentative structure.

Key features include:

- Token-aware text chunking using `tiktoken`.
- Overlapping sliding windows to preserve context across document sections.
- Contextual relevance assessment against the essay's thesis and objectives.
- Confidence-based filtering of extracted material.
- Merging and organisation of overlapping results.
- Structured analytical note extraction.

Extracted notes contain information such as:

- Relevant quotations.
- Context surrounding the evidence.
- Explanations of its potential usefulness.
- Analytical categories.
- Importance scores.

Notes are organised into categories including supporting arguments, counterarguments, definitions, complications, theoretical frameworks, and background information.

Structured outputs are validated against an expected JSON format, with retry handling for malformed responses.

This stage aims to create an intermediate representation of the source material that can be used during subsequent essay generation.

### 2. Multi-Candidate Section Generation

**Implementation:** `essay_writer.py`

The second stage generates the essay section by section.

For each section, the system retrieves relevant analytical notes and uses them alongside the section's objectives and the essay's broader argument.

Instead of accepting the first generated passage, the system produces multiple candidate drafts and compares them.

The selection process uses repeated pairwise comparisons, in which an evaluator judges competing candidates and the results are used to identify a preferred version.

The system also maintains the accumulated essay context. Previously generated sections inform subsequent generation, helping later passages remain connected to the developing argument.

This approach is intended to support:

- Consistency with the central thesis.
- Relevance to the section's purpose.
- Integration of source evidence.
- Continuity between sections.
- More deliberate selection between alternative formulations.

### 3. Iterative Document Refinement

**Implementation:** `essay_refiner.py`

Once the initial essay has been assembled, the system performs a further refinement stage.

Rather than making isolated edits to individual sentences, the refiner evaluates alternative versions of the document as a whole.

It generates competing revisions and uses pairwise comparative evaluation to select preferred versions.

The comparison process also considers reversed candidate ordering, helping to investigate and reduce the influence of presentation order on evaluator decisions.

This stage is designed to improve the coherence and consistency of the completed essay beyond what can be achieved through section-level generation alone.

## Technical Implementation

The project combines several techniques for managing language-model-based generation:

| Component | Purpose |
|---|---|
| Token-aware chunking | Processes long source documents within model context limits |
| Overlapping windows | Preserves context between adjacent text segments |
| Contextual relevance assessment | Identifies evidence relevant to the essay's thesis |
| Structured JSON extraction | Represents source material as reusable analytical notes |
| Multi-candidate generation | Produces alternative section drafts |
| Pairwise comparative evaluation | Selects between competing generated passages |
| Accumulated essay context | Conditions later sections on previously generated content |
| Iterative refinement | Evaluates alternative versions of the completed essay |

The implementation uses Python to orchestrate the different stages of the pipeline, with configuration files and prompt templates controlling aspects of the generation process.

The system is designed around separate modules for evidence extraction, writing, refinement, and text processing.

## Research Motivation

A central challenge in academic text generation is producing writing that does more than sound plausible.

An essay must engage with a specific question, develop a sustained argument, interpret evidence, acknowledge alternative perspectives, and maintain coherence across its sections.

Single-pass generation can produce fluent prose, but fluency alone does not guarantee that the resulting essay is analytically convincing or sufficiently grounded in its sources.

This project explores an alternative approach: decomposing academic writing into a sequence of connected processes, each with a distinct role in constructing and evaluating the final document.

The underlying motivation is to investigate how language models can support more structured forms of long-form generation, particularly where argumentation and evidence use are central to the task.

## Limitations and Future Work

The project provides a practical implementation of multi-stage academic text generation, but several limitations remain.

### Evaluation scale

The initial assessment involved five essays. Although all five received marks between 80 and 90, this is a limited sample and does not establish that the system will perform similarly across different subjects, essay questions, or assessment contexts.

### Lack of controlled comparison

The assessment did not isolate the contribution of individual pipeline components. It therefore cannot establish whether the results were attributable to evidence extraction, multi-candidate generation, comparative evaluation, iterative refinement, or their combination.

### Evaluator reliability

Pairwise LLM evaluation introduces potential limitations, including positional bias, inconsistent judgements, and sensitivity to prompt wording. Repeated comparisons and reversed candidate ordering offer partial safeguards but do not eliminate these issues.

### Subject specialisation

The project was initially developed around particular academic essay tasks, with prompts and assessment assumptions informed by History and Film Studies. Its applicability to other disciplines requires further investigation.

### Proposed experimental work

Future work could include:

- Comparing the complete pipeline against single-pass essay generation.
- Evaluating the contribution of each individual pipeline stage.
- Measuring evidence fidelity and citation accuracy.
- Assessing thesis adherence and argumentative coherence.
- Investigating the consistency of pairwise LLM evaluation.
- Testing performance across a wider range of academic disciplines.
- Conducting larger-scale blind assessments with independent human evaluators.

A more systematic evaluation would help establish which aspects of the architecture contribute most meaningfully to the quality of generated academic writing.

## Repository Structure

```text
essay-generator/
├── cleaned_texts/
├── prompts/
├── raw_texts/
├── config.yml
├── dump_notes.py
├── essay_intro.txt
├── essay_notetaker.py
├── essay_plan.txt
├── essay_question.txt
├── essay_refiner.py
├── essay_structure.yml
├── essay_writer.py
├── final_essay.txt
├── final_essay_edited.txt
├── notes_output.json
├── text_cleaner.py
└── README.md
```

## Running the Project

The system is configured through its YAML configuration files and prompt templates.

To run the project:

1. Clone the repository.
2. Install the required Python dependencies.
3. Configure the relevant language-model API credentials.
4. Review the essay question, thesis, source documents, and essay structure.
5. Adjust the configuration and prompts as required.
6. Run the evidence extraction, essay generation, and refinement stages.

The exact execution requirements depend on the configuration and API dependencies used by the project.

## Project Significance

This project explores the design of a structured generation pipeline for long-form academic writing.

Its central contribution is the integration of thesis-conditioned evidence extraction, structured analytical representations, multi-candidate generation, comparative selection, and document-level refinement into a single workflow.

Rather than treating essay generation as a single prompt-response interaction, it approaches writing as a staged process involving evidence selection, argument development, candidate evaluation, and revision.

The project provides a foundation for further investigation into evidence-grounded natural language generation, long-form text evaluation, and the use of language models in academic writing.

## Author

**Jake Sutton**

NLP | Computational Linguistics | Digital Humanities
