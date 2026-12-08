import sys

numbers_list = [number for number in range(1_000_000)]

numbers_generator = (number for number in range(1_000_000))

print("List object size:")
print(sys.getsizeof(numbers_list), "bytes")

print("Generator object size:")
print(sys.getsizeof(numbers_generator), "bytes")
