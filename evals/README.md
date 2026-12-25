# Evaluating Stubby’s Multi-Module RAG Baseline

Milestone 1 is complete. These observations describe the text-based baseline and provide comparison cases for the agent execution loop in Milestone 2.

After testing the basic RAG workflow, I found two weaknesses: mentioning a filename does not reliably target that document, and questions needing information from both PDFs can receive incomplete answers. This document records those findings and provides a structure for further evaluation.

I'm evaluating the full pipeline: whether retrieval supplies the right evidence, whether the answer model uses it completely and faithfully, and whether citations support the answer. A failure can happen before the answer model receives any context.

The recorded failures describe the baseline before filename filtering and LLM query planning were added. The improvement section describes the updated implementation; results from rerunning these cases against it are still to be recorded.

## Evaluation material and status

The current fixture is the `EVAL_A` module, using [policy.pdf](EVAL_A/policy.pdf) and [source.pdf](EVAL_A/source.pdf). [cases.json](cases.json) defines 12 cases with questions, required claims and expected supporting passages. They cover direct facts, explanations, negation/false premises and insufficient evidence. Expected answers are semantic references, not exact wording requirements.

The case file defines expectations; it is not a results log. It does not currently contain a question combining facts from both PDFs. The findings below come from my testing, while the suggested follow-up cases remain to be recorded and rerun systematically.

The questions and generated answers for one filename-targeting failure and one multi-part failure are recorded below. The exact Ollama model/version, run settings, retrieved passages and repetition counts remain unrecorded. There are no measured pass rates or completed automated test results in this document. Broader testing and evaluation remain pending, including module isolation, which this single-module fixture cannot establish.

## 1. Filename targeting

**Observed baseline weakness:** Mentioning `policy.pdf` in a question did not restrict retrieval to that file. Stubby searched all indexed PDFs in the selected module and could miss the requested document.

### Recorded example from my testing

Question:

> According to policy.pdf, what is the author's name

Returned answer:

> The provided passages do not explicitly mention the author's name of the policy.pdf. The documents discuss clinton, Rubin, and other individuals, but not an author

Reported sources used: only `source.pdf`.

The expected answer is **Felix**, supported by `policy.pdf`, page 1 (the existing `policy_author` case, whose question includes a final question mark). The answer fails to identify the author despite the fact being available in the fixture. The reported source selection contains only the other PDF, supporting the finding that naming `policy.pdf` did not enforce file targeting in this run. Ranked passage text and scores were not retained here, so the precise matches cannot be inspected from this record.

### Why filename targeting can fail

The baseline ask workflow passed question encodings and all module vectors to the matcher without a filename filter. The filename in the question was part of the query text, rather than an enforced constraint on candidate documents. A request that sounded file-specific could therefore receive passages from another PDF. Filename filtering is now present in the [ask workflow](../src/commands/ask/__init__.py); regression results remain to be recorded.

For evaluation, inspect whether the retrieved passage contains the requested fact from the named file, then check the answer and its citation. Merely seeing `policy.pdf` in the returned source list does not establish that the relevant passage was retrieved.

## 2. Multi-part coverage

**Observed baseline weakness:** A question asking for facts from both PDFs shared one retrieval stage. It could retrieve evidence for only one part, or the answer model could omit a part despite receiving both facts.

In the baseline, a question within the encoder's token limit produced one query vector and one top-k match list across the module. Longer questions could produce multiple match lists, but encoder preparation split by input length rather than deliberately decomposing the request into subquestions. Neither path guaranteed evidence for each requested part or each PDF. The updated workflow introduces LLM query planning before this encoder preparation.

This creates two separate failure points:

| Stage | Failure | Evidence needed to identify it |
| --- | --- | --- |
| Retrieval | Selected passages support only part of the question. | Map each requested fact to the actual passage text supplied to generation. |
| Generation | Both facts are supplied, but the answer omits one. | Compare every requested fact with both the supplied context and final answer. |

The baseline generation step supplied the original question and deduplicated matched passages in one model invocation, without a separate completeness check or further retrieval for missing parts. The updated [generation step](../src/commands/ask/generate_answer.py) groups evidence by focused query and requests a separate numbered answer for each part; completeness still needs evaluation.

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
- Query planner output: focused questions and filename scopes, or the clarification request. Check that rewriting preserves every requested fact, constraint and relationship without adding new requests.
- Ranked matches with scores and passage text, plus the deduplicated context actually supplied to generation.
- Generated answer, inline citations and returned source references.
- Separate judgments for retrieval coverage, answer completeness, faithfulness to supplied passages and citation support.

`AskResponse.sources` lists retrieved filename/page pairs. It does not expose ranked passage text or prove that a claim is supported. Inspecting retrieval requires retaining the intermediate matches and documents separately; the CLI's `Sources:` list alone cannot distinguish these failures.

For answerable questions, record retrieval coverage as supported required facts divided by all required facts, and answer completeness as correctly answered required facts divided by all required facts. Check unsupported claims separately. For unanswerable cases, check acknowledgement of missing evidence and absence of guessing rather than expecting empty retrieval: Stubby currently returns nearest matches without a relevance threshold.

Repeat identical questions to observe generation variability, and retain each result rather than only the best answer. Repeat the individual questions alongside the combined version to see whether coverage changes when requests are combined. Report counts and settings before drawing conclusions about overall quality.

## Improvement approach and implementation

I kept filename filtering and refined the semantic-subquestion approach into an intermediary LLM step. This step reuses the selected local Ollama model to rewrite the original question into a structured set of focused retrieval queries. Together with API changes, this lets the pipeline encode and, when necessary, chunk each focused query separately for vector search.

The current source implements the following flow:

1. **Filename filtering.** Explicit PDF names restrict candidate documents within the selected module before planning. Unknown named PDFs produce an error. Focused queries can carry their own filename scopes within the available files.
2. **Structured LLM query rewriting.** The [query planner](../src/commands/ask/plan_query.py) uses the same selected Ollama model in a separate invocation before answer generation. It returns a validated `QueryPlan`: either `ready` with one to five `FocusedQuery` entries (`question` and `filenames`), or `needs_clarification` with a clarification question. Python validates the response structure and checks filename membership; the LLM is instructed to preserve the original intent, constraints and relationships.
3. **Focused query encoding and retrieval.** Each rewritten question is passed separately to the encoder. Token-budget chunking still applies if an individual focused question exceeds the encoder limit. Retrieval runs per focused query against its candidate vectors, with `k` matches per encoder chunk. Matches retain their original store row indices and remain grouped by focused query.
4. **Per-part answer structure.** Generation receives the original question alongside focused questions and their evidence groups. Its prompt requests a separate numbered answer for every part, with supporting citations or an explicit statement of missing evidence. This is an instruction to the model, rather than a programmatic guarantee of completeness.

For the recorded multi-part failure, the intended rewrite separates the textile-quota question from whether Felix is stated to be rich. The actual planner output for a rerun has not yet been recorded. Rewriting is intended to produce more focused vector searches; its effect on coverage must be measured rather than inferred from the new structure alone.

### API changes supporting the flow

- `AskResponse` adds `clarification: str | None`. A clarification outcome returns an empty answer and sources without retrieval or answer generation. The CLI prints the clarification question. Calls remain stateless; the caller resubmits the original question with the missing context.
- `generate_answer()` accepts optional `queries`, aligned with its match groups, to preserve the association between focused questions and evidence. Without `queries`, it retains the single-context path.
- `ask()` keeps its existing call signature, while `k` now limits matches per focused query's encoder chunk. Callers must handle the clarification outcome as well as an answer.

### Evaluation still needed

Rerun both recorded failures, retaining planner output, ranked passages and the final answer. Inspect filename targeting, rewrite fidelity, per-part retrieval coverage and answer completeness separately. Also exercise clarification outcomes and invalid planner responses. Increasing `k` alone does not enforce either file targeting or complete answers, and the intermediary planning call does not introduce a dynamic agent tool loop.

Filename filtering, structured query rewriting and grouped generation are present in the inspected source. Their effectiveness against the two weaknesses has not yet been demonstrated by recorded post-change results.
