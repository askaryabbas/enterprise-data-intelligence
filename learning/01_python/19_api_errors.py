import httpx

url = "https://jsonplaceholder.typicode.com/posts/99999"
try:
    response = httpx.get(url, timeout=10.0)
    response.raise_for_status()
    print(response.json())
except httpx.HTTPStatusError as error:
    print(
        f"Http Status Error: {error.response.status_code} - {error.response.reason_phrase}"
    )
except httpx.TimeoutException:
    print("The request timed out")
except httpx.RequestError as error:
    print(f"An error occurred while requesting {error.request}.")
except ValueError:
    print("Invalid JSON response")
