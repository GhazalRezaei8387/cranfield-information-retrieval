from collections import Counter
from preprocessing import tokenize


def build_inverted_index(documents):
    inverted_index = {}

    for document in documents:
        doc_id = document.doc_id
        tokens = tokenize(document.text)
        term_frequencies = Counter(tokens)

        for term, frequency in term_frequencies.items():
            if term not in inverted_index:
                inverted_index[term] = {}

            inverted_index[term][doc_id] = frequency

    return inverted_index
