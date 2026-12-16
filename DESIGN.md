# From input to evidence to reply

```mermaid
flowchart LR
  Q[Japanese input] --> A[FTS5 / BM25]
  Q --> B[Fixed style]
  Q --> C[Ruri / cosine]
  D[(Same example pool)] --> A
  D --> C
  M[Optional verified memory] -.-> B
  A --> G[Shared generator]
  B --> G
  C --> G
  G --> R[One reply per method]
```

## What is held constant?

The [production method](generate.py) calls the shared [turn builders](src/research_response.py). Each method uses the same basic facts, input and final system instruction. Groq serves GPT-OSS 120B with temperature 0.7, a 512-token limit, low reasoning effort and no SDK retries. Decision calls use temperature zero and a strict choice schema. The system and decision texts are synthetic replacements. [Prompt assembly](src/prompting.py) keeps IDs and scores out of the final prompt.

The CLI seeds a temporary SQLite database with five base sessions and two additional synthetic sources. [Corpus construction](src/evaluation_corpus.py) validates ordering, session boundaries and eligibility, maintains a five-turn window, and seals the expanded corpus. Only A and C use this expanded pool. The study UI, participant records, trial logging and speech pipeline are outside this release.

<a id="lexical"></a>

### A · Inspectable lexical baseline

SQLite keeps both indexes in memory. A searches contexts and replies. C embeds contexts alone. Run `python demo.py CASE` to inspect references. The [route tests](test_demo.py) check which search stages execute.

| Case | Last stage | Selection rule |
| --- | --- | --- |
| shift | ja | Japanese input triggers FTS5 over word runs and adjacent character pairs, using BM25. |
| plans | raw | Standard FTS5 matches any of up to 12 quoted word runs and ranks by BM25. |
| transit | bigram | After zero FTS hits or an SQLite operational error, count distinct overlapping two-character substrings from whitespace-stripped input in the concatenated context and reply. A single character is its own term. Keep positive scores, breaking ties by descending insertion ID. |
| lunch | recent | Return up to five examples by descending insertion ID with zero relevance scores. |

The first nonempty stage wins. No extra examples are added to reach five. Overlap ties preserve descending insertion ID. Last-resort examples still enter the prompt. Their presence does not imply relevance.

### B · Prepared persona and optional recall

The model routes each live input to normal or recall. Normal skips the catalog. Recall filters registered summaries by evidence eligibility, then presents only IDs and labels for selection. A selected record is checked again before its summary enters the prompt. Missing or ambiguous evidence marks the memory unconfirmed. Routing, catalog, matching and invalid-choice errors stop that trial. See [the implementation](src/persona_memories.py).

The default catalog is empty. The `--catalog` fixture exercises the populated path without deciding the research condition. Registering extra chats never adds memories automatically. Without API calls, inspection follows the no-key branch. Tests mock the SDK boundary and cannot measure decision accuracy.

### C · Local dense retrieval

The model encodes preceding contexts in batches of eight with separate query and passage prefixes, masked mean pooling and L2 normalization. The 512-dimensional float32 vectors are stored in a temporary SQLite index. Loading verifies model hashes, index contents and corpus version. A stable sort ranks exact dot products. A live input is encoded at query time. The offline cache only replays encoder outputs for the bundled inputs.

<a id="assets"></a>

### Model files

Save [model.onnx](https://huggingface.co/onnx-community/ruri-v3-130m-ONNX/resolve/cbd305d39c17cc58375ceb29586996e7d98d48c0/onnx/model.onnx) and [tokenizer.json](https://huggingface.co/cl-nagoya/ruri-v3-130m/resolve/e3114c6ee10dbab8b4b235fbc6dcf9dd4d5ac1a6/tokenizer.json) together under `./model`. [The encoder](src/dense_retrieval.py) checks their SHA-256 digests. To refresh the offline fixture after changing synthetic inputs, run `python encode.py ./model`. Keep model weights outside Git.

## Evaluation and iteration

1. **Control retrieval coverage.** Expanding the corpus can change which examples are eligible. Build A and C from a common pool, respect session boundaries and check candidate IDs before comparing ranks. Specify the B catalog separately.
2. **Inspect failures upstream.** Review empty results, weak lexical ties, irrelevant dense hits and unsupported claims separately. Record whether a retrieved example actually helps. More hits alone say little about response quality.
3. **Freeze the protocol before rating.** Define B's recall setting, expected evidence, input set and generation settings in advance. Present replies individually with method and corpus size hidden. Use a seven-point overall resemblance rating and six diagnostic items covering wording, response pattern, memory, relationship, values and affect. Keep unjudgeable responses missing. Compare matched inputs by evaluator and scenario.
4. **Separate the presentation study.** The planned main comparison holds the generated sentence fixed across text, generic synthetic speech and reconstructed speech. Space repeated items apart and balance order. Compare paired ratings within each participant and reply. Voice differences can reflect prosody or intelligibility as well as familiarity.

Perceived resemblance is subjective. Neither an embedding score nor a high rating validates a person's identity or memories. The synthetic checks exercise software behavior only. This release excludes the human study, audio pipeline and unpublished outcomes.
