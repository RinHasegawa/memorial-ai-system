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

<a id="lexical"></a>

### A · Inspectable lexical baseline

SQLite keeps both indexes in memory. A searches contexts and replies. C embeds contexts alone. Try each case with `python demo.py CASE --json` and read A's route from left to right.

| Case | Last stage | Selection rule |
| --- | --- | --- |
| shift | ja | Japanese input triggers FTS5 over word runs and adjacent character pairs, using BM25. |
| plans | raw | Standard FTS5 matches any of up to 12 quoted word runs and ranks by BM25. |
| transit | bigram | After zero FTS hits or an SQLite operational error, count distinct overlapping two-character substrings from whitespace-stripped input in the concatenated context and reply. A single character is its own term. Keep positive scores, breaking ties by descending insertion ID. |
| lunch | recent | Return up to five examples by descending insertion ID with zero relevance scores. |

Each successful stage stops the search. FTS scores are sign-flipped for display. Scores from different stages are not comparable. The preview suppresses unrelated last-resort replies, but the optional model request still includes those examples for style. Route metadata stays outside the prompt.

### B · Separate style from factual recall

The research implementation supports a model decision about whether recall is needed, followed by selection among prepared summaries with validated evidence IDs. Adding conversations to the retrieval pool does not populate that catalog. The evaluation definition is still under review.

The demo defaults to one invented style rule. With `--recall`, a literal cue and topic label replace the model decision. The catalog points to a fictional example. The code checks the source, topic and exact quote before attaching a memory. A missing reference returns no memory. This guards against broken links but cannot verify the truth of the source or guarantee model compliance.

### C · Semantic retrieval on CPU

Japanese Ruri v3-130m represents paraphrases beyond shared character sequences. [encode.py](encode.py) prefixes queries and passages separately, mean-pools unpadded token states and normalizes each 512-dimensional vector. Only the preceding context is embedded for each candidate. Exact cosine scoring costs O(N × 512) per query before sorting and avoids approximate index tuning for a small pool. Even an unrelated query returns neighbors. Scores across A and C use different scales.

The bundled cache covers seven fictional contexts and six queries. The SHA-256 check detects fixture drift. To rebuild, use a compatible local Ruri v3-130m ONNX export with a last_hidden_state output and matching tokenizer.json and model.onnx files. Keep the model outside the checkout. Different exports can change rankings.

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
