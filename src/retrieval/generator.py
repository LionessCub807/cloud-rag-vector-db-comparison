
import time

import boto3

from src.common.config import (
    AWS_REGION,
    GENERATION_MODEL_ID,
    GENERATION_MAX_TOKENS,
    GENERATION_TEMPERATURE
)

from src.retrieval.prompts import SYSTEM_PROMPT


class ResponseGenerator:
    """Generate grounded answers using Amazon Bedrock."""

    def __init__(
        self,
        model_id: str = GENERATION_MODEL_ID,
        client=None
    ):
        self.model_id = model_id

        self.client = client or boto3.client(
            "bedrock-runtime",
            region_name=AWS_REGION
        )

    def generate(self, prompt: str) -> dict:

        started = time.perf_counter()

        response = self.client.converse(
            modelId=self.model_id,

            system=[
                {"text": SYSTEM_PROMPT}
            ],

            messages=[
                {
                    "role": "user",
                    "content": [
                        {"text": prompt}
                    ]
                }
            ],

            inferenceConfig={
                "maxTokens": GENERATION_MAX_TOKENS,
                "temperature": GENERATION_TEMPERATURE
            }
        )

        latency_ms = (
            time.perf_counter() - started
        ) * 1000

        content = response[
            "output"
        ]["message"]["content"]

        answer = "\n".join(
            item["text"]
            for item in content
            if "text" in item
        ).strip()

        usage = response["usage"]

        return {
            "answer": answer,
            "model_id": self.model_id,
            "input_tokens": usage["inputTokens"],
            "output_tokens": usage["outputTokens"],
            "total_tokens": usage["totalTokens"],
            "latency_ms": latency_ms,
            "stop_reason": response.get(
                "stopReason"
            )
        }
