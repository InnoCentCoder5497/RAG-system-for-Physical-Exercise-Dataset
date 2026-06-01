# RAG system for Physical Exercise Dataset

Data taken from https://github.com/yuhonas/free-exercise-db

# Retrieval Evalutaion
## Evaluation Metrics
```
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
```
## Constraints Evaluation Metrics
- **specific_exercise** = No
- **muscle_group** = contraint - muscle - precision @ 5 with primary muscles
- **equipment_constraint** = constraint - equipment - should match (yes and No)
- **routine** - contraint - muscle - precision @ 5 

Running evaluation on RAG V1
============================================================
Overall RETRIEVAL EVALUATION RESULTS - RAG V1


|    | Query Type           |   Recall@5 (%) |   Recall@10 (%) |   MRR (%) |   Recall@1 (%) |   Precision@1 (%) |   Muscle Precision@5 (%) |   Equipment Match (%) |
|---:|:---------------------|---------------:|----------------:|----------:|---------------:|------------------:|-------------------------:|----------------------:|
|  0 | Overall              |        5.55556 |         7.77778 |   3.16722 |            nan |         nan       |                 nan      |                   nan |
|  1 | equipment_constraint |        0       |         0       |   2       |            nan |         nan       |                 nan      |                   100 |
|  2 | muscle_group         |        6.06061 |        12.1212  |   3.53535 |            nan |           3.63636 |                  14.5455 |                   nan |
|  3 | routine              |        0       |         0       |   0.70922 |            nan |         nan       |                  26.6667 |                   nan |
|  4 | specific_exercise    |        7.14286 |         7.14286 |   3.57143 |              0 |         nan       |                 nan      |                   nan |


Running evaluation on RAG V2
============================================================
RETRIEVAL EVALUATION RESULTS - RAG V2


|    | Query Type           |   Recall@5 (%) |   Recall@10 (%) |   MRR (%) |   Recall@1 (%) |   Precision@1 (%) |   Muscle Precision@5 (%) |   Equipment Match (%) |
|---:|:---------------------|---------------:|----------------:|----------:|---------------:|------------------:|-------------------------:|----------------------:|
|  0 | Overall              |       17.7778  |         20.5556 |   21.2865 |       nan      |         nan       |                      nan |                   nan |
|  1 | equipment_constraint |       16.6667  |         16.6667 |   50      |       nan      |         nan       |                      nan |                   100 |
|  2 | muscle_group         |        9.09091 |         16.6667 |   12.5997 |       nan      |           5.45455 |                       20 |                   nan |
|  3 | routine              |        0       |          0      |    0      |       nan      |         nan       |                       20 |                   nan |
|  4 | specific_exercise    |       28.5714  |         28.5714 |   28.5714 |        28.5714 |         nan       |                      nan |                   nan |
