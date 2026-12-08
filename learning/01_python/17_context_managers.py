class ModelSession:
    def __init__(self, model="quentin 3.5"):
        self.model = model
        print(f"Initializing model session for {self.model}.")

    def __enter__(self):
        print("Entering the model session.")
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        print("Cleaning up the model session.")
        return False  # Do not suppress exceptions

    def generate(self, prompt):
        return f"Processing: {prompt}"


with ModelSession() as session:
    result = session.generate("What is AI?")
    print(result)
