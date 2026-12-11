import math

def calculate_idf(inverted_index, total_documents):
    idf = {}

    for term, postings in inverted_index.items():
        df = len(postings)
        idf[term] = math.log(total_documents / df)

    return idf


def calculate_tf_idf(inverted_index, idf):
    tf_idf = {}

    for term, postings in inverted_index.items():
        tf_idf[term] = {}

        for doc_id, frequency in postings.items():
            tf_idf[term][doc_id] = frequency * idf[term]

    return tf_idf


def calculate_document_lengths(inverted_index, tf_idf, documents):
    document_lengths = {}

    for document in documents:
        doc_id = document.doc_id
        squared_sum = 0

        for term, postings in inverted_index.items():

            if doc_id in postings:
                weight = tf_idf[term][doc_id]
                squared_sum += weight ** 2

        document_lengths[doc_id] = math.sqrt(squared_sum)

    return document_lengths
