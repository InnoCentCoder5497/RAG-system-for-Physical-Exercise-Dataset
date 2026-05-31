from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

def get_embedding_model(model = None):
    embedding_model = OllamaEmbeddings(
        model="mxbai-embed-large" if not model else model,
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

def get_retrieval_golden_dataset():
    return [
        {
            "query": "How do I do Zercher Squats with proper form?",
            "relevant_exercises": ["Zercher Squat"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "What are the steps for Romanian Deadlift?",
            "relevant_exercises": ["Romanian Deadlift"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Best dumbbell exercises for chest",
            "relevant_exercises": ["Dumbbell Bench Press", "Incline Dumbbell Press", "Dumbbell Flyes"],
            "query_type": "muscle_group",
            "constraints": {
                "muscle": ["chest"]
            },
        },
        {
            "query": "How to perform Pull Ups correctly?",
            "relevant_exercises": ["Pull Ups"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Best exercises for bigger biceps",
            "relevant_exercises": ["Barbell Curl", "Hammer Curl", "Concentration Curls"],
            "query_type": "muscle_group",
            "constraints": {
                "muscle": ["biceps"]
            },
        },
        {
            "query": "Bulgarian Split Squat instructions and form",
            "relevant_exercises": ["Bulgarian Split Squat"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Bodyweight leg exercises for beginners",
            "relevant_exercises": ["Bodyweight Squat", "Lunges", "Glute Bridge"],
            "query_type": "equipment_constraint",
            "constraints": {
                "equipment": "body only"
            },
        },
        {
            "query": "How to do Overhead Press with proper technique?",
            "relevant_exercises": ["Overhead Press"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Best core and abs exercises",
            "relevant_exercises": ["Plank", "Hanging Leg Raise", "Cable Crunch"],
            "query_type": "muscle_group",
            "constraints": {
                "muscle": ["abdominals", "lower back"]
            },
        },
        {
            "query": "Beginner back workout with dumbbells",
            "relevant_exercises": ["One Arm Dumbbell Row", "Bent Over Row"],
            "query_type": "routine",
            "constraints": {
                "equipment": "dumbbell",
                "muscle": ["lats", "middle back", "lower back", "traps"]
            },
        },
        {
            "query": "How to perform Front Squat correctly?",
            "relevant_exercises": ["Front Squat"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Hamstring stretch exercises",
            "relevant_exercises": ["Seated Hamstring Stretch", "Lying Hamstring Stretch"],
            "query_type": "muscle_group",
            "constraints": {
                "muscle": ["hamstrings"]
            },
        },
        {
            "query": "Shoulder exercises without equipment",
            "relevant_exercises": ["Pike Push Up", "Handstand Push Up"],
            "query_type": "equipment_constraint",
            "constraints": {
                "equipment": "body only"
            },
        },
        {
            "query": "Best tricep exercises with dumbbells",
            "relevant_exercises": ["Dumbbell Tricep Extension", "Skull Crushers"],
            "query_type": "muscle_group",
            "constraints": {
                "muscle": ["triceps"]
            },
        },
        {
            "query": "How to do Conventional Deadlift with good form?",
            "relevant_exercises": ["Deadlift"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Exercises for strong glutes",
            "relevant_exercises": ["Hip Thrust", "Glute Bridge", "Romanian Deadlift"],
            "query_type": "muscle_group",
            "constraints": {
                "muscle": ["glutes"]
            },
        },
        {
            "query": "How to perform Bench Press correctly?",
            "relevant_exercises": ["Bench Press"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Best exercises for rear delts",
            "relevant_exercises": ["Face Pull", "Rear Delt Fly", "Bent Over Row"],
            "query_type": "muscle_group",
            "constraints": {
                "muscle": ["shoulders"]
            },
        },
        {
            "query": "Lat pulldown variations",
            "relevant_exercises": ["Lat Pulldown"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Calf raise exercises",
            "relevant_exercises": ["Standing Calf Raise", "Seated Calf Raise"],
            "query_type": "muscle_group",
            "constraints": {
                "muscle": ["calves"]
            },
        },
        {
            "query": "How to do Goblet Squat?",
            "relevant_exercises": ["Goblet Squat"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Exercises for wider back",
            "relevant_exercises": ["Pull Ups", "Lat Pulldown", "Bent Over Row"],
            "query_type": "muscle_group",
            "constraints": {
                "muscle": ["lats","middle back","lower back","traps"]
            },
        },
        {
            "query": "Beginner shoulder workout",
            "relevant_exercises": ["Overhead Press", "Lateral Raise", "Front Raise"],
            "query_type": "routine",
            "constraints": {
                "equipment": None,
                "muscle": ["shoulders"]
            },
        },
        {
            "query": "How to do Russian Twists?",
            "relevant_exercises": ["Russian Twist"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Best quadriceps exercises",
            "relevant_exercises": ["Leg Extension", "Leg Press", "Squats"],
            "query_type": "muscle_group",
            "constraints": {
                "muscle": ["quadriceps"]
            },
        },
        {
            "query": "Tricep dips variations",
            "relevant_exercises": ["Dips"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "How to perform Lunges correctly?",
            "relevant_exercises": ["Lunges"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Ab roller exercise guide",
            "relevant_exercises": ["Ab Roller"],
            "query_type": "specific_exercise",
            "constraints": {},
        },
        {
            "query": "Best forearm exercises",
            "relevant_exercises": ["Wrist Curls", "Reverse Wrist Curls"],
            "query_type": "muscle_group",
            "constraints": {
                "muscle": ["forearms"]
            },
        },
        {
            "query": "Full Abs workout for beginners",
            "relevant_exercises": ["Bodyweight Squat", "Push Ups", "Pull Ups", "Plank"],
            "query_type": "routine",
            "constraints": {
                "equipment": "body only",
                "muscle": ["abdominals"]
            },
        }
    ]
