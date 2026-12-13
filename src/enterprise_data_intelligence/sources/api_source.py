from collections.abc import Iterator

import httpx

from enterprise_data_intelligence.exceptions import DataLoadError
from enterprise_data_intelligence.http_client import get_json
from enterprise_data_intelligence.sources.base import DataSource


class APISource(DataSource):
    def __init__(self, user_ids: tuple[int, ...] = (1, 2)):

        self.user_ids = user_ids

    def records(self) -> Iterator[object]:

        with httpx.Client(
            base_url=("https://jsonplaceholder.typicode.com"),
            timeout=10.0,
            headers={"Accept": "application/json", "User-Agent": "EDI/0.4"},
        ) as client:
            for user_id in self.user_ids:
                posts = get_json(
                    client=client, endpoint="/posts", params={"userId": user_id}
                )

                if not isinstance(posts, list):
                    raise DataLoadError("Expected a list of posts")

                for post in posts:
                    if not isinstance(post, dict):
                        yield post
                        continue

                    yield {
                        "id": post.get("id"),
                        "title": post.get("title"),
                        "department": "External API",
                        "content": post.get("body"),
                    }
