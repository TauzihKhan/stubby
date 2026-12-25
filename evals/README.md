# Evaluating Stubby's Basic RAG Pipeline

After testing the basic RAG workflow, I found two weaknesses: mentioning a filename does not reliably target that document, and questions needing information from both PDFs can receive incomplete answers. This document records those findings and provides a structure for further evaluation.

I'm evaluating the full pipeline: whether retrieval supplies the right evidence, whether the answer model uses it completely and faithfully, and whether citations support the answer. A failure can happen before the answer model receives any context.

## Evaluation material and status

The current fixture is the `EVAL_A` module, using [policy.pdf](EVAL_A/policy.pdf) and [source.pdf](EVAL_A/source.pdf). [cases.json](cases.json) defines 12 cases with questions, required claims and expected supporting passages. They cover direct facts, explanations, negation/false premises and insufficient evidence. Expected answers are semantic references, not exact wording requirements.

The case file defines expectations; it is not a results log. It does not currently contain a question combining facts from both PDFs. The findings below come from my testing, while the suggested follow-up cases remain to be recorded and rerun systematically.

The questions and generated answers for one filename-targeting failure and one multi-part failure are recorded below. The exact Ollama model/version, run settings, retrieved passages and repetition counts remain unrecorded. There are no measured pass rates or completed automated test results in this document. Broader testing and evaluation remain pending, including module isolation, which this single-module fixture cannot establish.

## 1. Filename targeting

**Observed weakness:** Mentioning `policy.pdf` in a question does not restrict retrieval to that file. Stubby searches all indexed PDFs in the selected module and may miss the requested document.

### Recorded example from my testing

Question:

> According to policy.pdf, what is the author's name

Returned answer:

> The provided passages do not explicitly mention the author's name of the policy.pdf. The documents discuss clinton, Rubin, and other individuals, but not an author

Reported sources used: only `source.pdf`.

The expected answer is **Felix**, supported by `policy.pdf`, page 1 (the existing `policy_author` case, whose question includes a final question mark). The answer fails to identify the author despite the fact being available in the fixture. The reported source selection contains only the other PDF, supporting the finding that naming `policy.pdf` did not enforce file targeting in this run. Ranked passage text and scores were not retained here, so the precise matches cannot be inspected from this record.

### Why filename targeting can fail

The current [ask workflow](../src/commands/ask/__init__.py) passes question encodings and all module vectors to the [matcher](../src/commands/ask/match_k_best.py). There is no filename filter. The filename in the question is part of the query text, rather than an enforced constraint on candidate documents. A request that sounds file-specific can therefore receive passages from another PDF.

For evaluation, inspect whether the retrieved passage contains the requested fact from the named file, then check the answer and its citation. Merely seeing `policy.pdf` in the returned source list does not establish that the relevant passage was retrieved.

## 2. Multi-part coverage

**Observed weakness:** A question asking for facts from both PDFs shares one retrieval stage. It may retrieve evidence for only one part, or the answer model may omit a part despite receiving both facts.

For a question within the encoder's token limit, the complete question produces one query vector and one top-k match list across the module. Longer questions can produce multiple match lists, but [question preparation](../src/commands/ask/input_encoder.py) splits by input length rather than deliberately decomposing the request into subquestions. Neither path guarantees evidence for each requested part or each PDF.

This creates two separate failure points:

| Stage | Failure | Evidence needed to identify it |
| --- | --- | --- |
| Retrieval | Selected passages support only part of the question. | Map each requested fact to the actual passage text supplied to generation. |
| Generation | Both facts are supplied, but the answer omits one. | Compare every requested fact with both the supplied context and final answer. |

The [generation step](../src/commands/ask/generate_answer.py) supplies the original question and deduplicated matched passages in one model invocation. It does not perform a separate completeness check or retrieve again for a missing part.

### Recorded example from my testing

Question:

> According to the case, how did Chinese manufacturers evade U.S. textile quotas? and is felix stated to be rich

Returned answer (terminal line wrapping removed):

> According to the case, Chinese manufacturers evaded U.S. textile quotas by mislabeling textile products and "transshipping" them through Hong Kong [source.pdf, p. 3]. This practice was prevalent enough for U.S. customs officials to seize $137 million in illegal Chinese textile transshipments bound for the United States in 1992 [source.pdf, p. 3]. However, the case does not provide information on the personal wealth of Felix.
>
> Regarding the second part of the question, there is no mention of Felix's wealth in the provided passages. Therefore, it cannot be confirmed whether Felix is stated to be rich.

The fixture's existing case expectations identify the evidence needed for each part:

| Requested part | Expected answer | Supporting reference |
| --- | --- | --- |
| How manufacturers evaded textile quotas | They mislabeled textile products and transshipped them through Hong Kong. | `source.pdf`, page 3 (`source_textile_quota_evasion`) |
| Whether Felix is stated to be rich | No. The policy explicitly states that Felix is **not rich**. | `policy.pdf`, page 5 (`policy_rich`) |

The response answers the quota-evasion part consistently with the expected facts, but treats Felix's wealth as unavailable even though the fixture contains the answer. This is an observed failure to cover both parts. The extra $137 million claim is part of the recorded output; its support has not been separately assessed here.

My accompanying report said that only `policy.pdf` was used, while the answer visibly cites only `source.pdf`. This discrepancy remains unresolved: inline citations show what the answer claims to cite, not the complete retrieved context. Without the actual matched passages, I cannot determine whether the Felix evidence was missing from retrieval or supplied and then overlooked by the answer model. The answer's assertion that the passages contain no wealth information does not establish which happened.

### Additional follow-up case

An illustrative follow-up question is:

> What are Felix's cats called, and what position did Charlene Barshefsky hold when tasked with the China piracy strategy in 1993?

Using the existing case expectations, a complete answer needs Lara and Croft from `policy.pdf`, page 2, and Deputy United States Trade Representative from `source.pdf`, page 1. This combined question is a proposed regression case, not a recorded run result.

## How I'll record subsequent runs

Use an `EVAL_A` store containing only the two fixture PDFs. Upload rebuilds from every PDF in the module's raw directory, so older raw files must not remain in the evaluation module. Keep the store and settings fixed while comparing questions or repeated generations.

For each run, record:

- Date, code revision and any local changes; fixture/store version; encoder name; Ollama model tag/version; generation settings; and retrieval `k`.
- Exact question, required facts and expected supporting filenames/pages.
- Ranked matches with scores and passage text, plus the deduplicated context actually supplied to generation.
- Generated answer, inline citations and returned source references.
- Separate judgments for retrieval coverage, answer completeness, faithfulness to supplied passages and citation support.

`AskResponse.sources` lists retrieved filename/page pairs. It does not expose ranked passage text or prove that a claim is supported. Inspecting retrieval requires retaining the intermediate matches and documents separately; the CLI's `Sources:` list alone cannot distinguish these failures.

For answerable questions, record retrieval coverage as supported required facts divided by all required facts, and answer completeness as correctly answered required facts divided by all required facts. Check unsupported claims separately. For unanswerable cases, check acknowledgement of missing evidence and absence of guessing rather than expecting empty retrieval: Stubby currently returns nearest matches without a relevance threshold.

Repeat identical questions to observe generation variability, and retain each result rather than only the best answer. Repeat the individual questions alongside the combined version to see whether coverage changes when requests are combined. Report counts and settings before drawing conclusions about overall quality.

## Planned improvement sequence

My chosen approach is to address filename targeting first, then make retrieval and answer construction follow the semantic parts of a question:

1. **Filename filtering.** When a request explicitly targets a PDF, restrict retrieval candidates to that file within the selected module. This addresses the author-name failure before adding multi-part handling.
2. **Semantic subquestions.** Identify the distinct information requests in a question, preserving any filename constraint for the relevant part. For the recorded multi-part example, separate textile-quota evasion from whether Felix is stated to be rich. This decomposition should follow meaning rather than token length.
3. **Per-part retrieval.** Retrieve evidence independently for each subquestion, applying its filename constraint where specified. Keep passages associated with the part they support so one topic cannot consume the entire shared retrieval selection.
4. **Per-part answer structure.** Give each requested part an explicit answer with its supporting filename/page citations, or state that evidence is missing for that part. Check that every subquestion has a corresponding response before returning the combined answer.

I'll review and evaluate filename filtering as its own increment, then follow with semantic subquestions, per-part retrieval and per-part answer structure. Rerun the recorded failures after the relevant changes and inspect retrieval coverage separately from answer completeness. Increasing `k` alone does not enforce either file targeting or complete answers, and adding an agentic loop does not by itself establish that these weaknesses are resolved.

This is the planned improvement approach; it has not been implemented or validated. The two weaknesses remain open.
