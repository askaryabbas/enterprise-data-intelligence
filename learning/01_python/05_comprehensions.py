documents = [
    {"title": "Leave Policy", "department": "HR"},
    {"title": "Refund Policy", "department": "Finance"},
    {"title": "Remote Work", "department": "HR"},
    {"title": "Security Policy", "department": "IT"},
]

hr_documents = [document for document in documents if document["department"] == "HR"]

titles = [document["title"] for document in hr_documents]

print(titles)
