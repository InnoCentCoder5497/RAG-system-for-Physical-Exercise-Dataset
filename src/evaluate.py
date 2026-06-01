import pandas as pd
from utils import get_embedding_model, get_vector_store, get_retrieval_golden_dataset


def get_retriever(embed_model_name, collection_name):
    embed_model = get_embedding_model(embed_model_name)
    vec_store = get_vector_store(embed_model, collection_name=collection_name)
    
    def retriever_func(query, k = 10):
        retriever = vec_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "score_threshold": 0.35,
                "k": 50
            }
        )

        docs = retriever.invoke(query)
        return docs
    
    return retriever_func

def calc_recall_at_k(ground_truth, retrival_result, k):
    # Recall@K =(# relevant items in top K)/(total relevant items)
    return len(set(ground_truth) & set(retrival_result[:k])) / len(ground_truth)

def calc_precision_at_k(ground_truth, retrival_result, k):
    # Precision@K =(# relevant items in top K)/(K)
    return len(set(ground_truth) & set(retrival_result[:k])) / k

def calc_rr(top_truth, retrival_result):
    # RR = 1 / rank(first relevant result)
    rr = 0
    if top_truth in retrival_result:
        rr = 1 / (retrival_result.index(top_truth) + 1)
    
    return rr


def evaluate(retriever):
    golden_dataset = get_retrieval_golden_dataset()
    dataset_length = len(golden_dataset)
    results_data = []
    for data in golden_dataset:
        result = dict()
        retrived_exercises = []
        primary_muscles = set()
        equipment = set()
        ground_truth = data['relevant_exercises']
        query = data['query']
        query_type = data['query_type']
        query_constraints = data['constraints']
        
        result['query'] = query
        result['ground_truth'] = ground_truth
        result['query_type'] = query_type
        
        # Run Retriver
        docs = retriever(query)
        
        for doc in docs:
            retrived_exercises.append(doc.metadata['name'])
            equipment.update([doc.metadata['equipment']])
            primary_muscles.update(set(doc.metadata['p_muscles']))
          

            
        result['retrived_exercises top 5'] = retrived_exercises[:5]
        
        # Overall Metrics
        result['recall_5'] = calc_recall_at_k(ground_truth, retrived_exercises, k=5)
        result['recall_10'] = calc_recall_at_k(ground_truth, retrived_exercises, k=10)
        result['rr_val'] = calc_rr(ground_truth[0], retrived_exercises)
        # Specific metrics
        if query_type == 'specific_exercise':
            result['recall_1'] = calc_recall_at_k(ground_truth, retrived_exercises, k = 1)
        elif query_type == 'muscle_group':
            result['precision_5'] = calc_precision_at_k(ground_truth, retrived_exercises, k = 5)
            result['precision_5_muscles'] = calc_precision_at_k(query_constraints.get('muscle', {}), list(primary_muscles), k = 5)
        elif query_type == 'equipment_constraint':
            print(query_constraints['equipment'])  
            print(equipment)
            result['equipment_match'] = int(query_constraints['equipment'] in equipment)
        elif query_type == 'routine':
            result['precision_5_muscles'] = calc_precision_at_k(query_constraints.get('muscle', {}), list(primary_muscles), k = 5)
        
        results_data.append(result)
    
    return pd.DataFrame(results_data)

def build_metrics(results):
    overall_df = (
        results[['recall_5', 'recall_10', 'rr_val']]
        .mean()
        .mul(100)
        .to_frame()
        .T
    )
    overall_df.index = ['Overall']
    
    by_type = (
        results
        .groupby('query_type')[['recall_5', 'recall_10', 'rr_val', 'recall_1', 'precision_5', 'precision_5_muscles', 'equipment_match']]
        .mean()
        .mul(100)
    )
    
    summary = pd.concat([overall_df, by_type])

    # Friendly column names
    summary = summary.rename(columns={
        'recall_5': 'Recall@5 (%)',
        'recall_10': 'Recall@10 (%)',
        'rr_val': 'MRR (%)',
        'recall_1': 'Recall@1 (%)',
        'precision_5': 'Precision@1 (%)',
        'precision_5_muscles' : 'Muscle Precision@5 (%)',
        'equipment_match': 'Equipment Match (%)'
    })

    # Make query type a normal column instead of index
    summary = summary.reset_index(names='Query Type')
    return summary
    

def main():
    
    print('Running evaluation on RAG V1')
    ret_v1 = get_retriever("nomic-embed-text", 'fitness_data_v1')
    
    results = evaluate(ret_v1)
    summary_df = build_metrics(results)
    
    # Final Metrics
    print("="*60)
    print("Overall RETRIEVAL EVALUATION RESULTS - RAG V1")
    print("="*60)
    print(summary_df.to_markdown())
    print("="*60)
    # print(res_1)
    print('Running evaluation on RAG V2')
    ret_v2 = get_retriever("mxbai-embed-large", 'fitness_data_v3')
    
    results = evaluate(ret_v2)
    summary_df = build_metrics(results)
    
    # Final Metrics
    print("="*60)
    print("RETRIEVAL EVALUATION RESULTS - RAG V2")
    print("="*60)
    print(summary_df.to_markdown())
    print("="*60)
    # print(res_2)

if __name__ == '__main__':
    main()