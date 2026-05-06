import json
import os
import uuid

import redis
from fastapi import BackgroundTasks, FastAPI
from pydantic import BaseModel

from pipeline.graph import app, initialize_state

class SynthesiseRequest(BaseModel):
    topic: str

# Initialize Redis client using instance from Render, with a default fallback
r = redis.Redis(os.getenv("REDIS_URL", "redis://localhost:6379"))

api = FastAPI()


def run_pipeline(job_id: str, topic: str):
    r.set(job_id, json.dumps({"status": "RUNNING", "result": None}))
    result = app.invoke(initialize_state(topic))
    r.set(job_id, json.dumps({"status": "COMPLETE", "result": result["draft"]}))


@api.get("/results/{job_id}")
def get_result(job_id: str):
    raw = r.get(job_id)
    if raw is None:
        return {"status": "NOT_FOUND", "result": None}
    return json.loads(raw)


@api.post("/synthesise")
def synthesise(request: SynthesiseRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    r.set(job_id, json.dumps({"status": "QUEUED", "result": None}))
    # Run the pipeline after the response is sent so the client is not blocked waiting for it to finish    
    background_tasks.add_task(run_pipeline, job_id, request.topic)
    return {"job_id": job_id, "status": "QUEUED"}
