class AIModel:
    def __init__(self, name, provider):

        self.name = name
        self.provider = provider

    def display_info(self):

        print(f"Model: {self.name}")
        print(f"Provider: {self.provider}")


model1 = AIModel("Qwen 2.5", "Alibaba")
model2 = AIModel("Gemma", "Google")

model1.display_info()

model2.display_info()
