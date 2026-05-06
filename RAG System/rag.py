"""
RAG pipeline: retrieve relevant chunks then generate an answer with Amazon Nova Lite via Bedrock.
"""

import os
import json

import boto3
from dotenv import load_dotenv

from retriever import retrieve

load_dotenv()

MODEL = "amazon.nova-lite-v1:0"
TOP_K = 5

SYSTEM_PROMPT = """You are an expert AL (Advanced Level) Chemistry tutor.
Answer the student's question using ONLY the provided context excerpts from their chemistry textbook.
If the context does not contain enough information to answer fully, say so clearly.
Be concise, accurate, and use proper chemistry terminology.
When relevant, include equations, formulas, or step-by-step explanations."""


def _client():
    return boto3.client(
        "bedrock-runtime",
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    )


def build_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[Excerpt {i} - Page {c['page']}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def ask(question: str) -> str:
    chunks = retrieve(question, top_k=TOP_K)
    if not chunks:
        return "No relevant content found in the index. Please run ingest.py first."

    context = build_context(chunks)
    user_message = f"""Context from the textbook:

{context}

---

Student question: {question}"""

    response = _client().converse(
        modelId=MODEL,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": user_message}]}],
        inferenceConfig={"maxTokens": 1024, "temperature": 0.3},
    )
    return response["output"]["message"]["content"][0]["text"]


def ask_stream(question: str):
    """Yield answer tokens as they arrive (streaming version)."""
    chunks = retrieve(question, top_k=TOP_K)
    if not chunks:
        yield "No relevant content found in the index. Please run ingest.py first."
        return

    context = build_context(chunks)
    user_message = f"""Context from the textbook:

{context}

---

Student question: {question}"""

    response = _client().converse_stream(
        modelId=MODEL,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": user_message}]}],
        inferenceConfig={"maxTokens": 1024, "temperature": 0.3},
    )
    for event in response["stream"]:
        if "contentBlockDelta" in event:
            delta = event["contentBlockDelta"].get("delta", {})
            if "text" in delta:
                yield delta["text"]
