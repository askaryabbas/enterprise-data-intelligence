from functools import wraps


def log_execution(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        print(f"Starting: {function.__name__}")

        result = function(*args, **kwargs)

        print(f"Completed: {function.__name__}")

        return result

    return wrapper


@log_execution
def process_document(title):

    return f"Processed: {title}"


result = process_document("Refund Policy")

print(result)
