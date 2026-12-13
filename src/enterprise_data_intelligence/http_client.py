import random
import time

import httpx

from enterprise_data_intelligence.exceptions import DataLoadError

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def get_json(
    client: httpx.Client,
    endpoint: str,
    params: dict | None = None,
    max_attempts: int = 3,
) -> object:

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    for attempt in range(max_attempts):
        retry_after = None

        try:
            response = client.get(endpoint, params=params)

            response.raise_for_status()

            try:
                return response.json()

            except ValueError as error:
                raise DataLoadError("API returned invalid JSON") from error

        except httpx.HTTPStatusError as error:
            status = error.response.status_code

            if status not in RETRYABLE_STATUS_CODES or attempt == max_attempts - 1:
                raise DataLoadError(f"API returned HTTP {status}") from error

            retry_after = error.response.headers.get("Retry-After")

        except httpx.RequestError as error:
            if attempt == max_attempts - 1:
                raise DataLoadError(f"API request failed: {error}") from error

        delay = (2**attempt) + random.uniform(0, 0.25)

        if retry_after is not None:
            try:
                server_delay = int(retry_after)

            except ValueError as error:
                raise DataLoadError("Unsupported Retry-After format") from error

            delay = max(delay, server_delay)

        if delay > 30:
            raise DataLoadError("Required retry delay exceeds limit")

        print(f"Retrying in {delay:.2f} seconds")

        time.sleep(delay)

    raise DataLoadError("API retry attempts exhausted")
