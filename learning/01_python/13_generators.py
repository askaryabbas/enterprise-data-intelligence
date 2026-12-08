def generate_documents():
    print("Starting generator")
    yield "Policy A"
    print("Resuming generator")
    yield "Policy B"
    print("Generator finished")


documents = generate_documents()
print("Generator created")
print(next(documents))
print(next(documents))
print(next(documents, "No more documents"))
