from src.utils import get_embedding_model, get_vector_store

def main():
    collection_name = 'fitness_data_v3'
    embedding_model = get_embedding_model()
    
    vector_store = get_vector_store(embedding_model, collection_name=collection_name)
    
    query = "How do I do Zercher Squats?"
    
    results = vector_store.similarity_search(query=query, k = 5)
    
    for doc in results:
        print(doc.metadata)

if __name__ == '__main__':
    main()