import ir_datasets

from retrieval import fast_cosine_score, thresholded_cosine_score
from index import build_inverted_index

from weighting import (
    calculate_idf,
    calculate_tf_idf,
    calculate_document_lengths
)

from evaluation import (
    build_relevance_dict,
    calculate_precision_at_k,
    calculate_map,
    plot_precision_recall
)


def main():

    # Load Cranfield dataset
    dataset = ir_datasets.load("cranfield")

    documents = list(dataset.docs_iter())
    queries = list(dataset.queries_iter())
    qrels = list(dataset.qrels_iter())

    # Build inverted index
    inverted_index = build_inverted_index(documents)

    # Calculate IDF and TF-IDF
    idf = calculate_idf(inverted_index, len(documents))
    tf_idf = calculate_tf_idf(inverted_index, idf)

    # Calculate document vector lengths
    document_lengths = calculate_document_lengths(
        inverted_index,
        tf_idf,
        documents
    )

    # Build relevance dictionary
    relevance_dict = build_relevance_dict(qrels)

    # ---------------------------------
    # Question 1: Standard Retrieval
    # ---------------------------------

    all_results = {}

    for query in queries[:10]:

        results = fast_cosine_score(
            query.text,
            inverted_index,
            idf,
            tf_idf,
            document_lengths,
            k=len(documents)
        )

        all_results[query.query_id] = results

    # Display Top-10 results
    for query in queries[:10]:

        print(f"\nQuery {query.query_id} - Top 10 Results")

        for doc_id, score in all_results[query.query_id][:10]:
            print(f"Document ID: {doc_id}, Score: {score:.4f}")

    # Calculate Precision@10
    print("\nQuestion 1 - Precision@10")

    for query in queries[:10]:

        relevant_docs = relevance_dict.get(query.query_id, set())

        precision = calculate_precision_at_k(
            all_results[query.query_id],
            relevant_docs,
            k=10
        )

        print(f"Query {query.query_id}: {precision:.4f}")

    # Calculate MAP
    map_score = calculate_map(all_results, relevance_dict)
    print(f"\nQuestion 1 - MAP: {map_score:.4f}")

    # Plot Precision-Recall curves
    plot_precision_recall(
        all_results,
        relevance_dict,
        filename="precision_recall.png"
    )

    # ---------------------------------
    # Question 2: Thresholded Retrieval
    # ---------------------------------

    tau = 2.0
    thresholded_results = {}
    thresholded_details = {}

    for query in queries[:10]:

        output = thresholded_cosine_score(
            query.text,
            inverted_index,
            idf,
            tf_idf,
            document_lengths,
            tau=tau,
            k=len(documents)
        )

        thresholded_results[query.query_id] = output["topk_results"]
        thresholded_details[query.query_id] = output

    # Display Question 2 output for Query 1

    output = thresholded_details[queries[0].query_id]

    print("\nQuestion 2 - Detailed Output (Query 1)")

    print("\nFiltered Terms:")
    print(output["filtered_terms"])

    print("\nNumber of Candidate Documents:")
    print(len(output["candidates_A"]))

    print("\nTop-10 Results:")
    for doc_id, score in output["topk_results"][:10]:
        print(f"Document ID: {doc_id}, Score: {score:.4f}")
        
    # Calculate Precision@10
    print("\nQuestion 2 - Precision@10")

    for query in queries[:10]:

        relevant_docs = relevance_dict.get(query.query_id, set())

        precision = calculate_precision_at_k(
            thresholded_results[query.query_id],
            relevant_docs,
            k=10
        )

        print(f"Query {query.query_id}: {precision:.4f}")

    # Calculate MAP
    thresholded_map = calculate_map(
        thresholded_results,
        relevance_dict
    )

    print(f"\nQuestion 2 - MAP: {thresholded_map:.4f}")

    # Plot Precision-Recall curves
    plot_precision_recall(
        thresholded_results,
        relevance_dict,
        filename="precision_recall_q2.png"
    )

    # Verify candidate documents
    first_query_id = queries[0].query_id

    candidates = thresholded_details[first_query_id]["candidates_A"]
    topk = thresholded_details[first_query_id]["topk_results"]

    print("\nCandidate Validation:")
    print(all(doc_id in candidates for doc_id, score in topk))

if __name__ == "__main__":
    main()
