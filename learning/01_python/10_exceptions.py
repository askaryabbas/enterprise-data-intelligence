try:
    value = int("100")

except ValueError:
    print("Invalid integer")

else:
    print(f"Converted value: {value}")

finally:
    print("Conversion operation finished")
