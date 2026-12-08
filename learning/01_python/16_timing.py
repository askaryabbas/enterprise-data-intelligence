from functools import wraps
from time import perf_counter, sleep


def measure_time(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        start = perf_counter()

        try:
            return function(*args, **kwargs)

        finally:
            elapsed = perf_counter() - start

            print(f"{function.__name__} took {elapsed:.3f} seconds")

    return wrapper


@measure_time
def generate_embedding(text):

    sleep(0.5)

    return [0.12, 0.45, 0.78]


embedding = generate_embedding("Refund policy")

print(embedding)
