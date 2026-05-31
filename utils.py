from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

def get_embedding_model():
    embedding_model = OllamaEmbeddings(
        model="mxbai-embed-large",
        dimensions=1024,
    )
    return embedding_model
    
def get_vector_store(embedding_model, collection_name, persist_directory='./chroma_exercise.db'):
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={
            "hnsw:space": "cosine"
        }
    )
    
    return vector_store

def get_llm(model, temperature = 0.7):
    llm = ChatOllama(
        model=model,
        validate_model_on_init=True,
        temperature=temperature,
    )
    
    return llm
