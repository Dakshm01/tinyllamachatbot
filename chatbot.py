
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFacePipeline



llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    
    pipeline_kwargs={"max_new_tokens": 400, "temperature": 0.7},
)
model = ChatHuggingFace(llm=llm)

response = model.invoke("will ai take over humans?")
print(response.content)