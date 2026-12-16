"""Exact local cosine retrieval for the shared LINE evaluation corpus."""

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

from src.evaluation_corpus import (
    DEFAULT_CONTEXT_WINDOW, DEFAULT_LINE_SOURCE_PREFIX, DEFAULT_TOP_K, EXAMPLE_FIELDS,
    EvaluationCorpus, EvaluationCorpusError, encode_json, load_evaluation_corpus,
)


_FORMAT = "ruri-v3-130m-dense-v3"
_MODEL_ID = "cl-nagoya/ruri-v3-130m"
_ASSET_SHA256 = {
    "model.onnx": "1b9031dd54d448c236f8534e2256fabe73fe7b20dc8770d2490f1700119f98b4",
    "tokenizer.json": "0a94ac9a0a02c067bdef25b72ae9f4ee33f48f552e55988d444f6d25eeb1d062",
}
_QUERY_PREFIX = "検索クエリ: "
_PASSAGE_PREFIX = "検索文書: "
_DIMENSIONS = 512
_TOKEN_LIMIT = 8192


class DenseRetrievalError(ValueError):
    """An actionable retrieval failure safe to show in the research UI."""


@dataclass
class DenseSearchResult:
    examples: list[dict]
    scores: list[float]
    index_version: str


def _read_only(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _model_signature(model_dir: Path) -> str:
    hashes = {}
    try:
        for name, expected in _ASSET_SHA256.items():
            with (model_dir / name).open("rb") as asset:
                hashes[name] = hashlib.file_digest(asset, "sha256").hexdigest()
            if hashes[name] != expected:
                raise DenseRetrievalError("Ruri v3-130mの固定済みモデル資材と一致しません。")
    except OSError:
        raise DenseRetrievalError("分散表現のモデルまたはトークナイザーが見つかりません。") from None
    return hashlib.sha256(encode_json(hashes)).hexdigest()


def _prefixed(text: str, *, passage: bool) -> str:
    prefix = _PASSAGE_PREFIX if passage else _QUERY_PREFIX
    while text.startswith(prefix):
        text = text[len(prefix):]
    return prefix + text


class _Encoder:
    def __init__(self, model_dir: Path) -> None:
        try:
            import numpy
            import onnxruntime
            from tokenizers import Tokenizer
        except (ImportError, OSError):
            raise DenseRetrievalError("分散表現のローカル実行に必要なライブラリを読み込めません。") from None

        self.np = numpy
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        try:
            self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
            self.tokenizer.no_truncation()
            pad_token = "<pad>"
            pad_id = self.tokenizer.token_to_id(pad_token)
            if pad_id is None:
                raise ValueError("Missing model padding token")
            self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)
            self.session = onnxruntime.InferenceSession(
                str(model_dir / "model.onnx"),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self.input_names = {item.name for item in self.session.get_inputs()}
        except Exception:
            raise DenseRetrievalError("分散表現のモデルをCPUで読み込めません。") from None

    def encode(self, texts: list[str], *, passage: bool):
        np = self.np
        try:
            batch = self.tokenizer.encode_batch([_prefixed(text, passage=passage) for text in texts])
            if any(len(item.ids) > _TOKEN_LIMIT for item in batch):
                raise DenseRetrievalError("分散表現の入力がモデルの8192トークン上限を超えています。")
            mask = np.array([item.attention_mask for item in batch], dtype="int64")
            inputs = {
                "input_ids": np.array([item.ids for item in batch], dtype="int64"),
                "attention_mask": mask,
                "token_type_ids": np.array([item.type_ids for item in batch], dtype="int64"),
            }
            hidden = self.session.run(["last_hidden_state"], {key: inputs[key] for key in self.input_names})[0]
            if hidden.shape != (*mask.shape, _DIMENSIONS):
                raise ValueError("Unexpected token embedding shape")
            # Ruri's default mean pooling includes all unmasked tokens, including the prefix.
            pooled = (hidden * mask[..., None].astype("float32")).sum(axis=1, dtype="float32") / mask.sum(
                axis=1, keepdims=True, dtype="float32",
            )
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            if np.any(norms <= 0) or not np.isfinite(norms).all():
                raise ValueError("Invalid vector")
            return np.asarray(pooled / norms, dtype="<f4")
        except DenseRetrievalError:
            raise
        except Exception:
            raise DenseRetrievalError("文章をベクトルに変換できませんでした。") from None


def _index_hash(metadata: dict, rows: list) -> str:
    digest = hashlib.sha256(encode_json(metadata))
    for row in rows:
        digest.update(encode_json(row["source_id"]))
        digest.update(row["vector"])
    return digest.hexdigest()


def build_dense_index(
    db_path: Path, model_dir: Path, output: Path, *,
    context_window: int = DEFAULT_CONTEXT_WINDOW, source_prefix: str = DEFAULT_LINE_SOURCE_PREFIX,
) -> tuple[int, str]:
    """Store reconstructed LINE examples and their vectors in a separate SQLite snapshot."""
    try:
        for input_file in (db_path, *(model_dir / name for name in _ASSET_SHA256)):
            if input_file.resolve() == output.resolve() or (
                output.exists() and input_file.exists() and output.samefile(input_file)
            ):
                raise DenseRetrievalError("会話DB・モデルと索引DBには別のファイルを指定してください。")
        if output.exists():
            with closing(_read_only(output)) as existing:
                spec = existing.execute("SELECT spec FROM metadata").fetchone()
                if not spec or json.loads(spec[0]).get("format") != _FORMAT:
                    raise DenseRetrievalError("旧索引を保全するため、新しいファイル名を指定してください。")
        with closing(_read_only(db_path)) as conn:
            conn.execute("BEGIN")
            corpus = load_evaluation_corpus(conn, source_prefix, context_window)

        model_signature = _model_signature(model_dir)
        encoder = _Encoder(model_dir)
        rows = []
        for start in range(0, len(corpus.examples), 8):
            batch = corpus.examples[start:start + 8]
            vectors = encoder.encode([row["context_before"] for row in batch], passage=True)
            rows.extend(
                dict(row, vector=vector.tobytes())
                for row, vector in zip(batch, vectors, strict=True)
            )
        if _model_signature(model_dir) != model_signature:
            raise DenseRetrievalError("作成中に分散表現のモデルが変更されました。")

        metadata = {
            "format": _FORMAT, "model": _MODEL_ID, "model_signature": model_signature,
            "dimensions": _DIMENSIONS, "context_window": context_window,
            "source_prefix": source_prefix, "corpus_digest": corpus.digest,
        }
        version = _index_hash(metadata, rows)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".sqlite3", delete=False) as handle:
            staged = Path(handle.name)
        try:
            with closing(sqlite3.connect(staged)) as conn, conn:
                conn.execute("CREATE TABLE metadata (spec TEXT NOT NULL, version TEXT NOT NULL)")
                conn.execute(
                    """CREATE TABLE embeddings (
                        source_id TEXT PRIMARY KEY, context_before TEXT NOT NULL, reply TEXT NOT NULL,
                        sensitivity TEXT NOT NULL, reply_message_id TEXT NOT NULL,
                        context_message_ids TEXT NOT NULL, vector BLOB NOT NULL
                    )"""
                )
                conn.execute("INSERT INTO metadata VALUES (?, ?)", (encode_json(metadata).decode(), version))
                fields = (*EXAMPLE_FIELDS, "vector")
                conn.executemany(
                    "INSERT INTO embeddings (" + ", ".join(fields) + ") VALUES ("
                    + ", ".join("?" for _ in fields) + ")",
                    [tuple(row[field] for field in fields) for row in rows],
                )
            staged.replace(output)
        finally:
            staged.unlink(missing_ok=True)
        return len(rows), version
    except EvaluationCorpusError as exc:
        raise DenseRetrievalError(str(exc)) from None
    except (OSError, sqlite3.Error, AttributeError, json.JSONDecodeError):
        raise DenseRetrievalError("会話DBの読み取り、または分散表現の索引の保存ができませんでした。") from None


class _DenseRetriever:
    def __init__(self, index_version: str, corpus: EvaluationCorpus, rows: list, encoder: _Encoder) -> None:
        self.index_version = index_version
        self.corpus = corpus
        self.corpus_digest = corpus.digest
        self.encoder = encoder
        np = encoder.np
        self.matrix = np.frombuffer(b"".join(row["vector"] for row in rows), dtype="<f4").reshape(-1, _DIMENSIONS)
        if not np.isfinite(self.matrix).all() or not np.allclose(np.linalg.norm(self.matrix, axis=1), 1.0, atol=1e-4):
            raise DenseRetrievalError("分散表現の索引に不正なベクトルがあります。")

    def search(self, corpus: EvaluationCorpus, user_message: str, limit: int = DEFAULT_TOP_K) -> DenseSearchResult:
        if not user_message.strip() or limit < 1:
            raise DenseRetrievalError("発話と参照件数を指定してください。")
        if corpus.digest != self.corpus_digest:
            raise DenseRetrievalError("LINE資料または文脈件数が索引と一致しません。方式Cの索引を再構築してください。")
        query = self.encoder.encode([user_message], passage=False)[0]
        scores = self.matrix @ query
        ranked = self.encoder.np.argsort(-scores, kind="stable")[:limit]
        return DenseSearchResult(
            [self.corpus.examples[i] for i in ranked],
            [float(scores[i].clip(-1.0, 1.0)) for i in ranked],
            self.index_version,
        )


def load_dense_retriever(model_dir: str | Path, index_path: str | Path) -> _DenseRetriever:
    """Load a verified 130m model and an index bound to the original LINE snapshot."""
    if not Path(index_path).is_file():
        raise DenseRetrievalError("分散表現の索引が見つかりません。方式Cの索引を作成してください。")
    try:
        with closing(_read_only(Path(index_path))) as conn:
            spec, version = conn.execute("SELECT spec, version FROM metadata").fetchone()
            metadata = json.loads(spec)
            if (
                metadata["format"] != _FORMAT or metadata["model"] != _MODEL_ID
                or metadata["dimensions"] != _DIMENSIONS
            ):
                raise ValueError("Unexpected model or index format")
            rows = conn.execute("SELECT * FROM embeddings ORDER BY source_id").fetchall()
        if not rows or any(len(row["vector"]) != _DIMENSIONS * 4 for row in rows):
            raise ValueError("Unexpected index size")
        if _index_hash(metadata, rows) != version:
            raise ValueError("Index changed")
        corpus = EvaluationCorpus(
            metadata["source_prefix"], metadata["context_window"],
            [{name: row[name] for name in EXAMPLE_FIELDS} for row in rows],
        )
        if corpus.digest != metadata["corpus_digest"]:
            raise ValueError("Indexed examples changed")
    except (sqlite3.Error, KeyError, IndexError, ValueError, TypeError):
        raise DenseRetrievalError("分散表現の索引を検証できません。方式Cの索引を作り直してください。") from None

    model_dir = Path(model_dir)
    if _model_signature(model_dir) != metadata["model_signature"]:
        raise DenseRetrievalError("設定されたモデルと索引が一致しません。方式Cの索引を作り直してください。")
    return _DenseRetriever(version, corpus, rows, _Encoder(model_dir))
