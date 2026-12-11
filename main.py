
import ir_datasets

from retrieval import fast_cosine_score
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

    # Retrieve documents for the first 10 queries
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

    # Display Top-10 results for each query
    for query in queries[:10]:

        print(f"\nQuery {query.query_id} - Top 10 Results")

        for doc_id, score in all_results[query.query_id][:10]:
            print(f"Document ID: {doc_id}, Score: {score:.4f}")

    # Calculate Precision@10
    print("\nPrecision@10")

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
    print(f"\nMAP: {map_score:.4f}")

    # Plot Precision-Recall curves
    plot_precision_recall(all_results, relevance_dict)


if __name__ == "__main__":
    main()
