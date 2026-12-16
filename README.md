# Sophie Bot | Japanese dialogue generation

[日本語](README.ja.md) · [Architecture and evaluation](DESIGN.md) · [Tests](test_demo.py)

How much does the information supplied to a language model change the way a reply feels? This graduation research prototype explores that question in memorial AI. The broader study investigates how people who knew someone perceive resemblance when the same reply is presented in different ways.

> **Disclosure and privacy**
> Memorial AI research involves people who cannot speak for themselves and others whose messages may reveal private relationships. Even without names, distinctive wording, shared events and voices can identify people. For these reasons, parts of the system and study cannot be released here. We withhold original conversations, profiles, recordings, study prompts, participant ratings and unpublished materials. This repository demonstrates the methods with newly written examples. It cannot reproduce the private study or its results.

## Research status

| Workstream | Progress |
| --- | --- |
| Text generation | Three methods implemented. Formative evaluation is ongoing. The memory condition for B is still under review. |
| Voice synthesis | The voice synthesis system and model are in development. No audio or voice weights are distributed. |
| Main experiment | **Not yet conducted.** The plan is to compare text, generic synthetic speech and reconstructed speech using identical reply content. |

## One input, three ways to build context

The single-turn generation code uses seven newly written Kansai Japanese chats. [Follow the actual dispatch](generate.py) or inspect the [fixtures](fixtures.json). Every method shares the same basic facts and final model. The synthetic system and decision instructions replace private research prompts.

| Method | What reaches the model | Implementation |
| --- | --- | --- |
| A · Lexical | Up to five context/reply pairs. FTS5/BM25 over Japanese terms, then standard FTS, then character overlap, then descending insertion ID. | [Search and fallback](src/retrieval.py) |
| B · Prepared persona | Fixed style plus a verified summary only when the model requests recall and identifies a supported memory. No top-k search. | [Routing and evidence validation](src/persona_memories.py) |
| C · Dense | Up to five pairs selected by exact cosine similarity between the input and preceding dialogue contexts. Replies are excluded from embedding. | [Ruri on CPU](src/dense_retrieval.py) |

**An error worth inspecting.** For ごめん電車乗り遅れた (“Sorry, I missed the train”), both A and C rank a chat about falling asleep first. A matches ごめ and めん. C ranks the more relevant 一本逃したわ、10分くらい遅れる (“I missed one, I’ll be ten minutes late”) second. A reviewer can inspect the retrieved context separately from the quality of a generated reply. One example cannot establish a winner.

## Run locally

Use Python 3.12 with SQLite FTS5. From the repository root in a virtual environment, run

```sh
python -m pip install -r requirements.txt
python -X utf8 demo.py transit
python -m unittest -v
```

Offline inspection prints the prompts and source IDs. A runs directly, B reports `not_checked` without a model decision, and C searches cached Ruri vectors using the same ranking code. No response is fabricated. The ONNX test runs when `RURI_DIR` points to the [pinned assets](DESIGN.md#assets).

For the full pipeline, place those assets in `./model` and set `GROQ_API_KEY` outside the repository. **Only `--run` sends inputs and references to Groq and may incur charges. Use synthetic data only.**

```sh
python -X utf8 demo.py --model-dir ./model --text "今から駅向かうわ"
python -X utf8 demo.py transit --model-dir ./model --run
python -X utf8 demo.py curry --model-dir ./model --catalog --run
```

The first command runs local encoding only. The second uses an empty memory catalog. The third registers one synthetic memory. The model still decides whether to retrieve it. [Design, controls and evaluation](DESIGN.md)
