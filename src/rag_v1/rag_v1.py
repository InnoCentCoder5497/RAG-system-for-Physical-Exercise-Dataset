from src.utils import get_vector_store, get_embedding_model, get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def format_docs(docs):
    return '\n\n---\n\n'.join(doc.page_content for doc in docs)

def main():
    collection_name = 'fitness_data_v3'
    embedding_model = get_embedding_model()
    vector_store = get_vector_store(embedding_model, collection_name)
    
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 3,
            "filter": None
        }
    )
    
    llm = get_llm(model = 'gpt-oss')
    
    prompt = ChatPromptTemplate.from_template("""
    You are a professional trainer with knowledge of vast variety of exercises and you guide others so that they can perform exercises properly with maximum gain and minimal injury.
    
    Relevant Exercises:
    {context}
    
    Input:
    {query}
    
    Instructions:
    Given the relevant exercises to the user Query, answer in a consice and friendly way and always end with motivation.
    """)
    query = 'How to do bench press?'
    
    rag_chain = (
        {'context': retriever | format_docs, 'query': RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    x = rag_chain.invoke(query)
    print(x)

if __name__ == '__main__':
    main()