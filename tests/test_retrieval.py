import unittest
from unittest.mock import Mock, patch

import numpy as np

from fintrace.retrieval import EvidenceIndex, retrieve_evidence


class EvidenceRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.passages = [
            {"document": "report.pdf", "page": 2, "text": "Operating expenses rose due to higher labor costs."},
            {"document": "report.pdf", "page": 5, "text": "The company expanded its artificial intelligence portfolio."},
        ]
        self.documents = [{"chunks": self.passages}]

    def test_sparse_search_preserves_source_and_abstains_without_overlap(self):
        index = EvidenceIndex(self.documents)

        hits = index.retrieve("labor costs", top_k=1)

        self.assertEqual(len(hits), 1)
        self.assertEqual({key: hits[0][key] for key in self.passages[0]}, self.passages[0])
        self.assertGreater(hits[0]["score"], 0)
        self.assertEqual(index.retrieve("photosynthesis"), [])
        self.assertEqual(index.retrieve("   "), [])

    def test_sparse_search_handles_corpus_with_no_indexable_words(self):
        documents = [{"chunks": [{"document": "empty.txt", "page": 1, "text": "a and the"}]}]

        self.assertEqual(retrieve_evidence("and the", documents), [])

    @patch("fintrace.retrieval._load_embedding_model")
    def test_dense_search_reuses_passage_vectors_and_filters_weak_scores(self, load_model):
        model = Mock()
        load_model.return_value = model
        model.encode.side_effect = [
            np.array([[1.0, 0.0, 0.0]]),
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            np.array([[0.2, 0.2, np.sqrt(0.92)]]),
        ]
        index = EvidenceIndex(self.documents)

        hits = index.retrieve("payroll expense", use_embeddings=True)
        no_hits = index.retrieve("plant metabolism", use_embeddings=True)

        self.assertEqual([hit["page"] for hit in hits], [2])
        self.assertEqual(no_hits, [])
        self.assertEqual(
            [call.args[0] for call in model.encode.call_args_list],
            [["payroll expense"], [passage["text"] for passage in self.passages], ["plant metabolism"]],
        )
