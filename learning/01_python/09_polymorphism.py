from abc import ABC, abstractmethod


class BaseLLM(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass


class OllamaLLM(BaseLLM):
    def generate(self, prompt: str) -> str:
        return f"Ollama would process: {prompt}"


class CloudLLM(BaseLLM):
    def generate(self, prompt: str) -> str:
        return f"Cloud model would process: {prompt}"


def ask_model(model: BaseLLM, question: str):
    return model.generate(question)


local_model = OllamaLLM()
cloud_model = CloudLLM()
print(ask_model(local_model, "What is RAG?"))
print(ask_model(cloud_model, "What is RAG?"))
