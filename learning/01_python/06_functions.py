def calculate_accuracy(correct, total) -> float:
    if total <= 0:
        raise ValueError("Total must be positive")
    if correct < 0 or correct > total:
        raise ValueError("Invalid correct prediction count")

    return correct / total


result = calculate_accuracy(185, 200)

print(f"Model accuracy: {result:.2%}")
