# feedback.py
import os, json, time, uuid, hashlib, boto3
from flask import Blueprint, request, jsonify

bp = Blueprint("feedback", __name__)

s3 = boto3.client("s3", region_name=os.getenv("AWS_REGION", "eu-west-3"))
BUCKET = os.getenv("S3_BUCKET", "pa-solo-artifacts-eu-west-3")

def _sha256(txt: str) -> str:
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()

def save_feedback(prefix: str, data: dict):
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    y, m, d = time.strftime("%Y"), time.strftime("%m"), time.strftime("%d")
    key = f"{prefix}/{y}/{m}/{d}/{uuid.uuid4().hex}.jsonl"
    record = {
        "timestamp": now,
        "type": data.get("type"),
        "input_text_sha256": _sha256(data.get("input_text", "")),
        "input_text_sample": data.get("input_text", ""),
        "output": data.get("output", ""),
        "user_comment": data.get("user_comment", ""),
        "latency_ms": data.get("latency_ms", None),
        "app_version": data.get("app_version", "")
    }
    body = json.dumps(record, ensure_ascii=False) + "\n"
    s3.put_object(Bucket=BUCKET, Key=key, Body=body.encode("utf-8"))
    return key

@bp.route("/feedback/<kind>", methods=["POST"])
def handle_feedback(kind):
    """
    kind = 'positive' ou 'negative'
    Body JSON :
    {
      "type": "summary" | "qg",
      "input_text": "...",
      "output": "...",
      "user_comment": "optionnel",
      "latency_ms": 1234
    }
    """
    if kind not in ["positive", "negative"]:
        return jsonify(error="type de feedback invalide"), 400

    data = request.get_json(force=True)
    prefix = f"feedback/{kind}"
    key = save_feedback(prefix, data)
    return jsonify({"status": "ok", "s3_key": key})
