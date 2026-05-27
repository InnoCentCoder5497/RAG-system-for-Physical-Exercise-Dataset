import json
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from uuid import uuid4

def prepare_documents_for_embedding(idx, exercise):
    name = exercise.get('name', f'exercise-{idx}')
    difficulty = exercise.get('level', 'beginner')
    equipment = exercise.get('equipment')
    p_muscles = None
    if exercise.get('primaryMuscles', []):
        p_muscles = ','.join(exercise.get('primaryMuscles', []))
    s_muscles = None
    if exercise.get('secondaryMuscles', []):
        s_muscles = ','.join(exercise.get('secondaryMuscles', []))

    category = exercise.get('category', 'other')
    instructions = '\n'.join([f'{step + 1}: {value}' for step, value in enumerate(exercise.get('instructions', ''))])
    
    text = f"""Name: {name}\nDifficulty Level: {difficulty}\nEquipment Required: {equipment}\nPrimary muscles: {p_muscles}\nSecondary muscles: {s_muscles}\nCategory: {category}\nInstructions: {instructions}"""
    
    metadata = {
        'name': name,
        'difficulty': difficulty,
        'equipment': equipment if equipment else 'None',
        'p_muscles': exercise.get('primaryMuscles') if exercise.get('primaryMuscles') else 'None',
        's_muscles': exercise.get('secondaryMuscles') if exercise.get('secondaryMuscles') else 'None',
        'category': category,
    }
    
    doc = Document(
        page_content=text,
        metadata=metadata,
        id=str(uuid4())
    )
    
    return doc


def main():
    embedding_model = OllamaEmbeddings(
        model="nomic-embed-text",
        dimensions=1024,
    )
    
    vector_store = Chroma(
        collection_name='fitness_data_v1',
        embedding_function=embedding_model,
        persist_directory='./chroma_exercise.db',
        collection_metadata={
            "hnsw:space": "cosine"
        }
    )
    
    with open('./data/exercises.json', 'r') as f:
        dataset = json.load(f)
        
    print(f'Total Exercises in dataset: {len(dataset)}')
    
    docs = []
    for idx, exercise in enumerate(dataset):
        doc = prepare_documents_for_embedding(idx, exercise)
        docs.append(doc)
        if (idx + 1) % 50 == 0 or (idx + 1) == len(dataset):
            print(f'Ingesting batch till {idx+1}')
            vector_store.add_documents(documents=docs)
            print(f"Added {idx + 1} exercises to Chroma.")
            docs = []
    
    results = vector_store.similarity_search(
        query="How do I do a Zercher Squats",
        k=5,
        filter={"category": "strength"}
    )
    
    for doc in results:
        print(doc.metadata)
        
    # {'category': 'strength', 'p_muscles': ['abdominals'], 'equipment': 'kettlebells', 'name': 'Kettlebell Pass Between The Legs', 's_muscles': ['glutes', 'hamstrings', 'shoulders'], 'difficulty': 'intermediate'}
    # {'category': 'strength', 'p_muscles': ['shoulders'], 's_muscles': ['abdominals', 'triceps'], 'difficulty': 'intermediate', 'name': 'See-Saw Press (Alternating Side Press)', 'equipment': 'dumbbell'}
    # {'category': 'strength', 'name': 'Ab Roller', 'equipment': 'other', 's_muscles': ['shoulders'], 'p_muscles': ['abdominals'], 'difficulty': 'intermediate'}
    # {'name': 'Close-Grip Push-Up off of a Dumbbell', 'category': 'strength', 's_muscles': ['abdominals', 'chest', 'shoulders'], 'difficulty': 'intermediate', 'equipment': 'body only', 'p_muscles': ['triceps']}
    # {'s_muscles': ['triceps'], 'name': 'Kettlebell Seesaw Press', 'category': 'strength', 'difficulty': 'intermediate', 'p_muscles': ['shoulders'], 'equipment': 'kettlebells'}

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f'Error {e.__traceback__}')
        raise