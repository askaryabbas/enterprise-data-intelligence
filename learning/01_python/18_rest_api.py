import httpx

url = "https://jsonplaceholder.typicode.com/posts"
response = httpx.get(url, params={"userId": 1}, timeout=10.0)
response.raise_for_status()
posts = response.json()  # a collection endpoint returns a LIST of post dicts

if not isinstance(posts, list):
    raise TypeError(f"Expected a list, got {type(posts).__name__}")

print(f"Status: {response.status_code} | posts returned: {len(posts)}")
for post in posts[:3]:
    print(f"ID: {post['id']} | UserID: {post['userId']} | Title: {post['title']}")

single = httpx.get(f"{url}/1", timeout=10.0).json()  # an item endpoint returns a dict
print(f"Single post -> ID: {single['id']} | Title: {single['title']}")
