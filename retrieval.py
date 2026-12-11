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
