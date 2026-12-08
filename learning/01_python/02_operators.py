total_predictions = 200
correct_predictions = 185

accuracy = correct_predictions / total_predictions

print("Accuracy:", accuracy)
print(f"Accuracy: {accuracy:.2%}")

october_revenue = 75000
november_revenue = 92000

growth = ((november_revenue - october_revenue) / october_revenue) * 100

print(f"Revenue growth: {growth:.2f}%")
