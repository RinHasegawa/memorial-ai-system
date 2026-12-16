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

The research prototype uses a common final instruction and GPT-OSS 120B via Groq. A and C attach examples with up to five preceding turns and one reply per example. B supplies a prepared persona. The portfolio replaces private instructions and data, uses one preceding turn, and exposes the final request in [generate.py](generate.py). IDs, scores and method names stay outside the model input to avoid cueing the model.

### A · Inspectable lexical baseline

SQLite makes the ranked matches inspectable on a laptop. The research pipeline uses full-text search and fallback matching. The demo indexes overlapping character pairs in an in-memory FTS5 table, scores matching contexts with BM25 and breaks ties by ID. It omits the separate fallback. Short grammatical endings can dominate sparse matches. Inspect the selected context before attributing an error to generation.

### B · Separate style from factual recall

The research implementation supports a model decision about whether recall is needed, followed by selection among prepared summaries with validated evidence IDs. Adding conversations to the retrieval pool does not populate that catalog. The evaluation definition is still under review.

The demo defaults to one invented style rule. With `--recall`, a literal cue and topic label replace the model decision. The catalog points to a fictional example. The code checks the source, topic and exact quote before attaching a memory. A missing reference returns no memory. This guards against broken links but cannot verify the truth of the source or guarantee model compliance.

### C · Semantic retrieval on CPU

Japanese Ruri v3-130m represents paraphrases beyond shared character sequences. [encode.py](encode.py) prefixes queries and passages separately, mean-pools unpadded token states and normalizes each 512-dimensional vector. Only the preceding context is embedded for each candidate. Exact cosine scoring costs O(N × 512) per query before sorting and avoids approximate index tuning for a small pool. Even an unrelated query returns neighbors. Scores across A and C use different scales.

The bundled cache covers seven fictional contexts and three queries. The SHA-256 check detects fixture drift. To rebuild, use a compatible local Ruri v3-130m ONNX export with a last_hidden_state output and matching tokenizer.json and model.onnx files. Keep the model outside the checkout. Different exports can change rankings.

```sh
python -m pip install -r requirements-encode.txt
python encode.py /path/to/local/model
python -m unittest -v
```

## Local inference

Start a trusted offline Japanese-capable model server supporting OpenAI-style chat completions on 127.0.0.1 port 8080. Use its model identifier in place of local.

```sh
python -X utf8 generate.py transit --run --model local
```

This sends three requests to the loopback server. Check the server's logging and routing settings. The adapter uses temperature zero for inspection. Outputs depend on the model. Tests mock the server. The default preview and request inspection perform no network calls.

## Evaluation and iteration

1. **Control retrieval coverage.** Expanding the corpus can change which examples are eligible. Build A and C from a common pool, respect session boundaries and check candidate IDs before comparing ranks. Specify the B catalog separately.
2. **Inspect failures upstream.** Review empty results, weak lexical ties, irrelevant dense hits and unsupported claims separately. Record whether a retrieved example actually helps. More hits alone say little about response quality.
3. **Freeze the protocol before rating.** Define B's recall setting, expected evidence, input set and generation settings in advance. Present replies individually with method and corpus size hidden. Use a seven-point overall resemblance rating and six diagnostic items covering wording, response pattern, memory, relationship, values and affect. Keep unjudgeable responses missing. Compare matched inputs by evaluator and scenario.
4. **Separate the presentation study.** The planned main comparison holds the generated sentence fixed across text, generic synthetic speech and reconstructed speech. Space repeated items apart and balance order. Compare paired ratings within each participant and reply. Voice differences can reflect prosody or intelligibility as well as familiarity.

Perceived resemblance is subjective. Neither an embedding score nor a high rating validates a person's identity or memories. The synthetic checks exercise software behavior only. This release excludes the human study, audio pipeline and unpublished outcomes.
