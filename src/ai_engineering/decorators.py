from functools import wraps
from time import perf_counter


def measure_time(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        start = perf_counter()

        try:
            return function(*args, **kwargs)

        finally:
            elapsed = perf_counter() - start

            print(f"{function.__name__} finished executing in {elapsed:.3f} seconds")

    return wrapper
