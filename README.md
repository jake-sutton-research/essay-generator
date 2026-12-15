# Evidence-Grounded Multi-Stage Academic Text Generation

A multi-stage natural language generation system exploring how structured evidence extraction, thesis-conditioned generation, comparative evaluation and iterative refinement can support long-form academic writing.

**Author:** Jake Sutton  
**Research interests:** NLP | Computational Linguistics | Digital Humanities

---

## Overview

Long-form academic writing presents several challenges for language generation systems. A model must do more than produce fluent sentences: it needs to identify relevant evidence, maintain a coherent argument, follow a defined structure, and ensure that individual sections contribute to an overarching thesis.

This project explores a modular approach to academic text generation by decomposing the writing process into multiple stages.

Rather than generating an entire essay in a single pass, the system extracts and organises relevant source material, generates candidate sections, compares alternative outputs, and refines the completed document.

The system was developed and applied to undergraduate essay questions in History and Film Studies, providing a practical setting in which to explore the relationship between structured language generation and academic writing.

## Key Results

### 5/5 essays scored within the 80–90 mark range

All five essays produced using the system received marks between **80 and 90** when assessed by professors at a leading university.

The essays were evaluated through blind examination: assessors were unaware of their generation method. They were marked according to the university's standard undergraduate assessment criteria.

| Assessment measure | Result |
|---|---|
| Essays assessed | 5 |
| Essays scoring 80–90 | 5 |
| Subject areas | History, Film Studies |
| Assessment method | Blind examination |
| Assessors | University professors |
| Assessment criteria | Standard undergraduate criteria |

This outcome provided a practical demonstration of the system's potential to support high-quality academic writing. It also motivated further exploration of multi-stage natural language generation, evidence-grounded text generation and iterative refinement.

These results represent a small practical evaluation rather than a controlled comparative study. Further investigation would be required to establish generalisability and isolate the contribution of individual system components.

---

## Research Question

The central research question motivating the project is:

> Can a multi-stage, evidence-informed generation architecture support the production of coherent, well-structured academic writing?

The project investigates this through the integration of evidence extraction, section-level generation, comparative candidate evaluation and whole-document refinement.

## System Architecture

The pipeline consists of three principal stages:

```text
        Source Documents
               +
       Essay Specification
               |
               v
    +------------------------+
    |   Evidence Extraction  |
    |                        |
    |  essay_notetaker.py    |
    +------------------------+
               |
               v
    +------------------------+
    |   Section Generation   |
    |                        |
    |   essay_writer.py      |
    +------------------------+
               |
               v
    +------------------------+
    |  Document Refinement   |
    |                        |
    |   essay_refiner.py     |
    +------------------------+
               |
               v
          Final Essay
```

### 1. Thesis-Conditioned Evidence Extraction

**Implementation:** `essay_notetaker.py`

The first stage processes source documents and identifies information relevant to the essay's central thesis and individual section objectives.

The system uses overlapping text windows to process source material in manageable chunks. Rather than relying exclusively on generic summarisation, it evaluates the usefulness of passages in relation to the essay's specific requirements.

Extracted information is organised into structured notes, which can include:

- Relevant quotations and supporting passages.
- Context surrounding the extracted evidence.
- Explanations of relevance to the essay.
- Evidence categories, such as supporting arguments, counterarguments, definitions, and theoretical context.
- Importance or usefulness scores.

Structured extraction helps separate the process of gathering evidence from the subsequent process of generating prose.

### 2. Multi-Candidate Section Generation

**Implementation:** `essay_writer.py`

The second stage generates individual essay sections using the structured evidence extracted previously.

Each section is informed by its intended purpose, the overarching thesis, relevant notes, and the essay's structural requirements.

Instead of accepting the first generated response, the system can produce multiple candidate versions of a section.

These candidates are evaluated comparatively using language-model judgements. Pairwise comparisons identify stronger alternatives, with repeated evaluations intended to reduce dependence on a single comparison.

The selected section is incorporated into the developing essay. Previously generated material can also provide context for subsequent sections, helping maintain continuity across the document.

### 3. Iterative Document Refinement

**Implementation:** `essay_refiner.py`

After the individual sections have been assembled, the system performs a further refinement stage.

Multiple alternative versions of the document can be generated and compared. The evaluation process considers the alternatives as complete documents rather than treating each section independently.

The refinement stage is intended to improve qualities such as:

- Overall coherence and consistency.
- Argumentative progression.
- Clarity and readability.
- Structural organisation.
- Redundancy and repetition.
- Alignment with the original essay requirements.

The final document is selected through comparative evaluation rather than relying solely on a single generated revision.

---

## Technical Implementation

The project is organised into separate modules, each responsible for a distinct part of the generation process.

| File | Responsibility |
|---|---|
| `essay_notetaker.py` | Source processing and structured evidence extraction |
| `essay_writer.py` | Section-level generation and candidate comparison |
| `essay_refiner.py` | Whole-document generation and refinement |
| `text_cleaner.py` | Text cleaning and preprocessing |
| `dump_notes.py` | Note inspection and output utilities |
| `essay_structure.yml` | Essay structure and section configuration |
| `config.yml` | Project configuration |

The implementation explores several techniques relevant to NLP and language-model orchestration:

- Token-aware text chunking.
- Overlapping sliding-window processing.
- Context-sensitive evidence relevance assessment.
- Structured information extraction.
- JSON-based outputs and validation.
- Multi-candidate text generation.
- Pairwise language-model evaluation.
- Iterative document refinement.
- Modular, configuration-driven processing.

## Research Motivation

A key motivation behind this project is the distinction between generating locally fluent text and producing a coherent long-form argument.

A single generation step may produce convincing paragraphs while struggling to maintain consistency across an entire essay. Separating evidence extraction, section generation, and document refinement provides an opportunity to investigate whether a more structured generation process can address some of these limitations.

The architecture also raises interesting questions about the use of language models as evaluators:

- Are comparative judgements more reliable when candidates are evaluated multiple times?
- Does reversing candidate order reduce positional bias?
- Does selecting from multiple candidate generations improve writing quality?
- Does providing structured evidence improve factual grounding?
- Does whole-document refinement improve coherence beyond section-level optimisation?

These questions provide a foundation for more systematic experimental evaluation.

## Limitations and Future Work

The current implementation is a prototype and should not be interpreted as a validated benchmark for academic writing quality.

Several limitations and opportunities for further research have been identified.

**Evaluation reliability**

Language-model-based evaluation can introduce inconsistencies, positional bias, and sensitivity to prompt wording. The selection process would benefit from more systematic validation.

**Evidence fidelity**

Extracted evidence and generated claims need to be evaluated against their original sources. Fluency alone does not establish factual accuracy or appropriate use of evidence.

**Comparative evaluation**

A useful next step would be to compare the multi-stage architecture against a conventional single-pass generation baseline under controlled conditions.

**Human evaluation**

The five assessed essays provide an encouraging initial result. A larger evaluation involving independent assessors, more essay questions and controlled comparisons would provide stronger evidence of the system's effectiveness.

**Generalisability**

The original implementation was developed around a particular academic writing context. Further work could investigate its applicability to other disciplines, essay formats, and research tasks.

**Efficiency**

Generating and comparing multiple candidates introduces additional computational cost. Future iterations could explore more efficient candidate selection and evaluation strategies.

## Potential Experimental Framework

A future evaluation could investigate the contribution of each stage independently.

| Experiment | Comparison |
|---|---|
| Generation strategy | Single-pass generation vs. multi-stage generation |
| Evidence extraction | Generation with vs. without structured evidence |
| Candidate selection | Single candidate vs. comparative selection |
| Evaluation strategy | Single judgement vs. repeated comparisons |
| Refinement | Section-level generation vs. whole-document refinement |

Possible evaluation dimensions include:

- Argumentative coherence.
- Evidence relevance and fidelity.
- Thesis adherence.
- Structural consistency.
- Redundancy.
- Linguistic quality.
- Human-assessed writing quality.

No controlled performance improvement is claimed at this stage.

---

## Repository Structure

```text
essay-generator/
│
├── cleaned_texts/
├── prompts/
├── raw_texts/
│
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
│
└── README.md
```

## Running the Project

The project is an experimental codebase. Before running it:

1. Clone the repository.
2. Install the dependencies required by the implementation.
3. Configure the language-model API credentials and settings.
4. Add the source documents and essay specification.
5. Run the relevant processing scripts in pipeline order.

```bash
git clone https://github.com/jake-sutton-research/essay-generator.git

cd essay-generator
```

Further setup instructions and dependency documentation can be added as the project is refactored into a reproducible release.

## Project Significance

This project explores how complex language-generation tasks can be decomposed into smaller, specialised stages.

Its central approach integrates:

1. Thesis-conditioned evidence extraction.
2. Structured representation of source material.
3. Multi-candidate section generation.
4. Comparative language-model evaluation.
5. Iterative whole-document refinement.

The blind academic assessment of five generated essays, all receiving marks between 80 and 90 across History and Film Studies, provides a particularly interesting practical motivation for further research.

The project offers a foundation for investigating long-form natural language generation, evidence-grounded writing, and the reliability of language models as evaluators.

---

## Author

**Jake Sutton**

NLP | Computational Linguistics | Digital Humanities

[GitHub](https://github.com/jake-sutton-research)
