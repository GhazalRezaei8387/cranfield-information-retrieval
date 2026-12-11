import matplotlib.pyplot as plt

def build_relevance_dict(qrels):
    relevance_dict = {}

    for qrel in qrels:

        if qrel.relevance > 0:
            query_id = qrel.query_id
            doc_id = qrel.doc_id

            if query_id not in relevance_dict:
                relevance_dict[query_id] = set()

            relevance_dict[query_id].add(doc_id)

    return relevance_dict


def calculate_precision_at_k(results, relevant_docs, k=10):
    top_k = results[:k]

    relevant_count = 0

    for doc_id, score in top_k:
        if doc_id in relevant_docs:
            relevant_count += 1

    if not top_k:
        return 0.0

    return relevant_count / len(top_k)


def calculate_average_precision(results, relevant_docs):
    relevant_count = 0
    precision_sum = 0.0

    for rank, (doc_id, score) in enumerate(results, start=1):

        if doc_id in relevant_docs:
            relevant_count += 1
            precision_at_rank = relevant_count / rank
            precision_sum += precision_at_rank

    if not relevant_docs:
        return 0.0

    return precision_sum / len(relevant_docs)


def calculate_map(all_results, relevance_dict):
    average_precisions = []

    for query_id, results in all_results.items():
        relevant_docs = relevance_dict.get(query_id, set())

        ap = calculate_average_precision(
            results,
            relevant_docs
        )

        average_precisions.append(ap)

    if not average_precisions:
        return 0.0

    return sum(average_precisions) / len(average_precisions)


def plot_precision_recall(all_results, relevance_dict):

    for query_id, results in all_results.items():

        relevant_docs = relevance_dict.get(query_id, set())

        precisions = []
        recalls = []
        relevant_count = 0

        for rank, (doc_id, score) in enumerate(results, start=1):

            if doc_id in relevant_docs:
                relevant_count += 1

            precision = relevant_count / rank

            if relevant_docs:
                recall = relevant_count / len(relevant_docs)
            else:
                recall = 0.0

            precisions.append(precision)
            recalls.append(recall)

        plt.plot(
            recalls,
            precisions,
            marker="o",
            label=f"Query {query_id}"
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend()
    plt.grid()
    plt.savefig("precision_recall.png")
    plt.close()
