from collections import Counter
from preprocessing import tokenize
import heapq

def fast_cosine_score(
    query,
    inverted_index,
    idf,
    tf_idf,
    document_lengths,
    k=10
):
    scores = {doc_id: 0.0 for doc_id in document_lengths}

    query_terms = Counter(tokenize(query))

    for term, frequency in query_terms.items():

        if term not in inverted_index:
            continue

        query_weight = frequency * idf[term]
        postings = inverted_index[term]

        for doc_id in postings:
            document_weight = tf_idf[term][doc_id]
            scores[doc_id] += query_weight * document_weight

    for doc_id in scores:

        if document_lengths[doc_id] > 0:
            scores[doc_id] /= document_lengths[doc_id]

    top_k = heapq.nlargest(
        k,
        scores.items(),
        key=lambda item: item[1]
    )

    return top_k


def thresholded_cosine_score(
    query,
    inverted_index,
    idf,
    tf_idf,
    document_lengths,
    tau=2.0,
    k=10
):
    # Filter query terms based on IDF threshold
    query_terms = Counter(tokenize(query))

    filtered_terms = {
        term: frequency
        for term, frequency in query_terms.items()
        if term in idf and idf[term] >= tau
    }

    # Build candidate document set
    candidates_A = set()

    for term in filtered_terms:
        candidates_A.update(inverted_index[term].keys())

    # Calculate scores only for candidate documents
    scores = {
        doc_id: 0.0
        for doc_id in candidates_A
    }

    for term, frequency in filtered_terms.items():

        query_weight = frequency * idf[term]
        postings = inverted_index[term]

        for doc_id in postings:

            document_weight = tf_idf[term][doc_id]
            scores[doc_id] += query_weight * document_weight

    # Normalize scores
    for doc_id in scores:

        if document_lengths[doc_id] > 0:
            scores[doc_id] /= document_lengths[doc_id]

    # Return Top-K using heap
    top_k = heapq.nlargest(
        k,
        scores.items(),
        key=lambda item: item[1]
    )

    return {
        "filtered_terms": filtered_terms,
        "candidates_A": candidates_A,
        "topk_results": top_k
    }
