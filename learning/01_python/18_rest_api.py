import httpx

url = "https://jsonplaceholder.typicode.com/posts"
response = httpx.get(url, params={"userId": 1}, timeout=10.0)
response.raise_for_status()
data = response.json()
print(f"Status: {response.status_code}")
# print(f"ID: {data['id']}")
# print(f"UserID: {data['userId']}")
# print(f"Title: {data['title']}")
print(f"Body: {data['body']}")
