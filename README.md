# RAG system for Physical Exercise Dataset

Data taken from https://github.com/yuhonas/free-exercise-db

# Retrieval Evalutaion
results = {
    "specific_exercise": {
        "hit@1": ...,
        "mrr": ...
    },
    "muscle_group": {
        "recall@5": ...,
        "recall@10": ...,
        "precision@5": ...
    },
    "equipment_constraint": {
        "recall@5": ...,
        "constraint_precision": ...
    },
    "routine": {
        "recall@10": ...,
        "coverage": ...
    }
}

constraints

specific_exercise = No
muscle_group = contraint - muscle - precision @ 5 with primary muscles
equipment_constraint = constraint - equipment - should match (yes and No)
routine - both contraint - muscle - precision @ 5 & constraint - equipment - should match