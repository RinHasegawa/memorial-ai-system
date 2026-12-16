"""Optional local generation via an OpenAI-compatible loopback server."""
import argparse
import json
from http.client import HTTPConnection

from demo import DATA, compare

SYSTEM = ("仲のいい友達とのチャットです。自然な関西弁で短く一度だけ返してください。"
          "examplesは文脈と返答の例です。話し方の参考に限り、共有した記憶と扱わないでください。"
          "styleがあれば従ってください。過去の出来事はmemoryにある内容だけを根拠にし、"
          "不明なときは推測せずに伝えてください。")


def payload(packet, model):
    ctx = packet["context"].copy()
    if "examples" in ctx:
        ctx["examples"] = [hit["pair"] for hit in ctx["examples"]]
    return {"model": model, "temperature": 0, "max_tokens": 256, "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(
            {"context": ctx, "input": packet["query"]}, ensure_ascii=False)}]}


def complete(body):
    connection = HTTPConnection("127.0.0.1", 8080, timeout=120)
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local inference returned HTTP {response.status}")
        return json.load(response)["choices"][0]["message"]["content"]
    finally:
        connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=DATA["queries"])
    parser.add_argument("--model", default="local")
    parser.add_argument("--recall", action="store_true")
    parser.add_argument("--run", action="store_true", help="Call a local inference server")
    args = parser.parse_args()
    for packet in compare(args.case, args.recall):
        body = payload(packet, args.model)
        print(packet["method"], complete(body) if args.run else json.dumps(body, ensure_ascii=False))
