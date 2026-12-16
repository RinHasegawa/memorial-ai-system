"""Optional CPU rebuild of the synthetic vector cache."""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from demo import DATA, ROOT, fingerprint


def build(folder):
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    session = ort.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])

    def encode(text):
        tokens = tokenizer.encode(text)
        inputs = {"input_ids": tokens.ids, "attention_mask": tokens.attention_mask,
                  "token_type_ids": tokens.type_ids}
        feed = {i.name: np.array([inputs[i.name]], dtype=np.int64) for i in session.get_inputs()}
        # One unpadded sequence per call, including the task prefix.
        hidden = session.run(["last_hidden_state"], feed)[0]
        pooled = hidden[0].mean(axis=0)
        assert pooled.shape == (512,) and np.linalg.norm(pooled) > 0
        return [round(float(x), 7) for x in pooled / np.linalg.norm(pooled)]

    vectors = {k: encode("検索文書: " + v[0]) for k, v in DATA["examples"].items()}
    vectors.update({k: encode("検索クエリ: " + v) for k, v in DATA["queries"].items()})
    (ROOT / "vectors.json").write_text(json.dumps(
        {"sha256": fingerprint(), "vectors": vectors}, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
