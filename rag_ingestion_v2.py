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
    instructions = '\n'.join([f'Step {step + 1}: {value}' for step, value in enumerate(exercise.get('instructions', ''))])
    
    text = f"""
{name} - {category} Exercise

Level: {difficulty}
Equipment: {equipment}

Muscles Worked:
- Primary: {p_muscles}
- Secondary: {s_muscles}

How to Perform:
{instructions}

Purpose: Builds strength in {p_muscles}. Good for {category} training.
"""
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
        model="mxbai-embed-large"
    )
    
    vector_store = Chroma(
        collection_name='fitness_data_v3',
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
        
    # {'equipment': 'barbell', 'category': 'strength', 'p_muscles': ['quadriceps'], 'name': 'Zercher Squats', 's_muscles': ['calves', 'glutes', 'hamstrings'], 'difficulty': 'expert'}
    # {'p_muscles': ['quadriceps'], 'name': 'Jefferson Squats', 'equipment': 'barbell', 's_muscles': ['calves', 'glutes', 'hamstrings', 'lower back', 'traps'], 'category': 'strength', 'difficulty': 'intermediate'}
    # {'equipment': 'barbell', 'name': 'Narrow Stance Squats', 'difficulty': 'intermediate', 's_muscles': ['calves', 'glutes', 'hamstrings', 'lower back'], 'category': 'strength', 'p_muscles': ['quadriceps']}
    # {'category': 'strength', 'p_muscles': ['quadriceps'], 'name': 'Smith Machine Squat', 'difficulty': 'beginner', 'equipment': 'machine', 's_muscles': ['calves', 'glutes', 'hamstrings', 'lower back']}
    # {'name': 'Front Barbell Squat', 'difficulty': 'expert', 's_muscles': ['calves', 'glutes', 'hamstrings'], 'p_muscles': ['quadriceps'], 'category': 'strength', 'equipment': 'barbell'}

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f'Error {e.__traceback__}')
        raise