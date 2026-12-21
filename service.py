from fastapi import FastAPI
from pydantic import BaseModel

import pipeline

app = FastAPI()


class Ask(BaseModel):
    question: str
    context: str = ""
    team: str = "default"
    scope: str = "general"


@app.post("/ask")
def ask(body: Ask):
    return pipeline.answer(body.question, body.context, body.team, body.scope)