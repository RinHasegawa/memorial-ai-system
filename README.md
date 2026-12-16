# Sophie Bot | Japanese dialogue generation

[日本語](README.ja.md) · [Architecture and evaluation](DESIGN.md) · [Tests](test_demo.py)

How much does the information supplied to a language model change the way a reply feels? This graduation research prototype explores that question in memorial AI. The broader study investigates how people who knew someone perceive resemblance when the same reply is presented in different ways.

> **Disclosure and privacy**
> Memorial AI research involves people who cannot speak for themselves and others whose messages may reveal private relationships. Even without names, distinctive wording, shared events and voices can identify people. For these reasons, parts of the system and study cannot be released here. We withhold original conversations, profiles, recordings, study prompts, participant ratings and unpublished materials. This repository demonstrates the methods with newly written examples. It cannot reproduce the private study or its results.

The demo uses seven everyday chats between fictional friends in casual Kansai Japanese. No account, GPU, model download or API key is needed.

## Try a retrieval failure

Use Python 3.12+ with SQLite FTS5. Run from the repository root.

```sh
python -X utf8 demo.py transit
python -X utf8 demo.py curry --recall
python -X utf8 demo.py unknown --recall
python -X utf8 demo.py lunch
python -X utf8 demo.py transit --json
python -X utf8 generate.py transit
python -m unittest -v
```

For **ごめん電車乗り遅れた** (“Sorry, I missed the train”), inspect the first match in [the fixture](fixtures.json).

| Method | Evidence supplied to the generator | What happens here |
| --- | --- | --- |
| A · Lexical | SQLite FTS5/BM25 with fallback, up to five pairs | E7 is about falling asleep mid-chat. The apology matches two character pairs. |
| B · Persona | A fixed writing instruction, optionally one verified fictional memory | No examples. The preview reassures the friend. |
| C · Dense | Up to five pairs ranked by cosine similarity between Japanese Ruri embeddings | E2 wins. 一本逃したわ、10分くらい遅れる means “I missed one, I’ll be about ten minutes late.” |

A and C search the same examples. B has no top-k parameter. Try removing `--recall` from the curry command to see the evidence disappear. The unknown case shows why a dense nearest neighbor alone cannot establish a shared memory.

### How A handles a miss

Full-text search does not require an exact sentence match. For Japanese, A tries the Japanese index (`ja`), then standard FTS (`raw`). The first nonempty stage wins, even with fewer than five hits. If both miss or SQLite raises an operational error, A counts distinct matching character pairs in each context plus reply (`bigram`). For the train query, ごめ and めん outweigh the single match れた. If nothing overlaps, A returns the last inserted examples with zero scores (`recent`). These are unverified matches, so the preview suppresses the reply. [Inspect all four routes](DESIGN.md#lexical).

**Reading the output.** The arrow shows a deterministic preview that reuses a reply or applies a rule. The JSON trace shows the actual selected evidence. [generate.py](generate.py) prints the common generation request by default. To generate new text with your own local model, see [the optional setup](DESIGN.md#local-inference). This example illustrates one failure mode and establishes no ranking of the methods.

## Engineering scope

- [demo.py](demo.py) separates retrieval, memory validation and rendering.
- [encode.py](encode.py) builds a CPU embedding cache from synthetic context strings and queries. Tests catch stale caches and invalid references.
- [DESIGN.md](DESIGN.md) explains the research implementation, the simplified demo, evaluation controls and iteration decisions.

Research is ongoing. This repository contains no participant records, personal profiles, original prompts, study results, recordings or voice models. Use fictional material only. The demo cannot establish what a person would have said.
