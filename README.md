# Sophie Bot | Japanese dialogue generation

[日本語](README.ja.md) · [Architecture and evaluation](DESIGN.md) · [Tests](test_demo.py)

How much does the information supplied to a language model change the way a reply feels? This graduation research prototype explores that question in memorial AI. The broader study investigates how people who knew someone perceive resemblance when the same reply is presented in different ways.

This portfolio rebuild isolates the text pipeline. Seven invented exchanges about a floating railway, a star festival and other fictional events let you inspect every retrieval decision. No account, GPU, model download or API key is needed for the default demo.

## Try a retrieval failure

Use Python 3.12+ with SQLite FTS5. Run from the repository root.

```sh
python -X utf8 demo.py transit
python -X utf8 demo.py festival --recall
python -X utf8 demo.py unknown --recall
python -X utf8 demo.py transit --json
python -X utf8 generate.py transit
python -m unittest -v
```

For **電車に間に合わなかった** (“I missed the train”), inspect the first match in [the fixture](fixtures.json).

| Method | Evidence supplied to the generator | What happens here |
| --- | --- | --- |
| A · Lexical | Up to five context/reply pairs ranked by SQLite FTS5 BM25 | E7 wins on a shared verb ending, った. The kite repair is irrelevant. |
| B · Persona | A fixed writing instruction, optionally one verified fictional memory | No examples. The preview proposes thinking together. |
| C · Dense | Up to five pairs ranked by cosine similarity between Japanese Ruri embeddings | E2 wins. 空飛ぶ列車に乗り遅れた describes missing a flying train. |

A and C search the same examples. B has no top-k parameter. Try removing `--recall` from the festival command to see the evidence disappear. The unknown case shows why a dense nearest neighbor alone cannot establish a shared memory.

**Reading the output.** The arrow shows a deterministic preview that reuses a reply or applies a rule. The JSON trace shows the actual selected evidence. [generate.py](generate.py) prints the common generation request by default. To generate new text with your own local model, see [the optional setup](DESIGN.md#local-inference). This example illustrates one failure mode and establishes no ranking of the methods.

## Engineering scope

- [demo.py](demo.py) separates retrieval, memory validation and rendering.
- [encode.py](encode.py) builds a CPU embedding cache from synthetic context strings and queries. Tests catch stale caches and invalid references.
- [DESIGN.md](DESIGN.md) explains the research implementation, the simplified demo, evaluation controls and iteration decisions.

Research is ongoing. This repository contains no participant records, personal profiles, original prompts, study results, recordings or voice models. Use fictional material only. The demo cannot establish what a person would have said.
