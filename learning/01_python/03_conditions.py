document_count = 100
processed_count = 85

print(document_count == processed_count)
print(document_count != processed_count)
print(processed_count > 50)
print(processed_count >= 85)

if processed_count == document_count:
    print("All documents processed")
else:
    print("Processing is incomplete")
