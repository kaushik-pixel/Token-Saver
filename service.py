"""Let other apps call Token Saver over HTTP: uvicorn service:app

This endpoint has no login. Keep it on your own machine, or add authentication first.
"""
from fastapi import FastAPI
from pydantic import BaseModel

import pipeline

app = FastAPI()


class Ask(BaseModel):
    question: str
    context: str = ""
    team: str = "default"


@app.post("/ask")
def ask(body: Ask):
    out = pipeline.answer(body.question, body.context, body.team)
    keep = ("answer", "source", "model", "input_tokens", "output_tokens",
            "baseline_tokens", "tokens_removed", "cost_usd", "masked", "seconds")
    return {key: out[key] for key in keep}
