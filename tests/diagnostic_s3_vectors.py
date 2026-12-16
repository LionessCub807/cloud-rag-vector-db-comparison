
import json

import boto3

from botocore.exceptions import ClientError

from src.common.config import (
    S3_VECTOR_REGION,
    S3_VECTOR_BUCKET,
    S3_VECTOR_INDEX,
    EMBEDDING_DIMENSIONS
)


def main():

    client = boto3.client(
        "s3vectors",
        region_name=S3_VECTOR_REGION
    )

    print(f"AWS Region: {client.meta.region_name}")
    print(f"AWS Endpoint: {client.meta.endpoint_url}")

    target = {
        "vectorBucketName": S3_VECTOR_BUCKET,
        "indexName": S3_VECTOR_INDEX
    }

    embedding = [0.0] * EMBEDDING_DIMENSIONS

    embedding[0] = 1.0

    diagnostic_key = "__diagnostic_vector__"

    results = {}

    def test_operation(name, operation):

        try:

            response = operation()

            results[name] = {
                "status": "PASSED"
            }

            print(f"{name}: PASSED")

            return response

        except ClientError as error:

            details = error.response["Error"]

            results[name] = {
                "status": "FAILED",
                "error_code": details["Code"],
                "explicit_scp_deny": (
                    "service control policy"
                    in details["Message"].lower()
                )
            }

            print(
                f"{name}: FAILED | "
                f"{details['Code']}"
            )

            return None

    try:

        print("Starting S3 Vectors API diagnostic\n")

        test_operation(
            "GetIndex",
            lambda: client.get_index(
                **target
            )
        )

        test_operation(
            "ListVectors",
            lambda: client.list_vectors(
                **target,
                maxResults=1
            )
        )

        inserted = test_operation(
            "PutVectors",
            lambda: client.put_vectors(
                **target,
                vectors=[
                    {
                        "key": diagnostic_key,
                        "data": {
                            "float32": embedding
                        },
                        "metadata": {
                            "document_id": "diagnostic",
                            "text": "Diagnostic vector",
                            "metadata_json": "{}"
                        }
                    }
                ]
            )
        )

        response = test_operation(
            "QueryVectors",
            lambda: client.query_vectors(
                **target,
                queryVector={
                    "float32": embedding
                },
                topK=1,
                returnDistance=True,
                returnMetadata=True
            )
        )

        if response is not None:

            vectors = response.get("vectors", [])

            print(
                f"Query results returned: {len(vectors)}"
            )

            if vectors:

                print(
                    f"Returned key: {vectors[0]['key']}"
                )

        if inserted is not None:

            test_operation(
                "GetVectors",
                lambda: client.get_vectors(
                    **target,
                    keys=[diagnostic_key],
                    returnData=False,
                    returnMetadata=True
                )
            )

            test_operation(
                "DeleteVectors",
                lambda: client.delete_vectors(
                    **target,
                    keys=[diagnostic_key]
                )
            )

        else:

            print(
                "GetVectors and DeleteVectors skipped: "
                "diagnostic insertion failed"
            )

        print("\nDiagnostic summary:")

        print(json.dumps(results, indent=2))

    finally:

        client.close()


if __name__ == "__main__":

    main()
