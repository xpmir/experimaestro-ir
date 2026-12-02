"""Tests for the parquet-based hard negatives samplers (synthetic data)"""

import itertools

import numpy as np
import pytest

from datamaestro_ir.data.base import IDRecord
from datamaestro_ir.data.distillation import ListwiseDistillationSample
from xpmir.letor.distillation.samplers import (
    HardNegativesSampler,
    InterleaveDataset,
    InterleavedSampler,
    ParquetRowGroupsDataset,
)
from xpmir.rankers import ScoredDocument
from xpm_torch.datasets import IndexedDataset, InfiniteDataset

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
lighton = pytest.importorskip("datamaestro_ir.data.lighton")
if not hasattr(lighton, "EmbeddingsFineTuningSamples"):
    pytest.skip(
        "datamaestro-ir without embeddings-fine-tuning", allow_module_level=True
    )


@pytest.fixture
def score_files(tmp_path):
    """Two files, 3 row groups each, 2 rows per row group (12 queries)"""
    paths = []
    qid = 0
    for file_ix in range(2):
        path = tmp_path / f"scores-{file_ix}.parquet"
        rows = {"query_id": [], "document_ids": [], "scores": []}
        for _ in range(6):
            rows["query_id"].append(qid)
            rows["document_ids"].append([qid * 100 + i for i in range(11)])
            rows["scores"].append([1.0] + [0.5] * 10)
            qid += 1
        pq.write_table(pa.table(rows), path, row_group_size=2)
        paths.append(path)
    return paths


def test_parquet_row_groups_sharding(score_files):
    dataset = ParquetRowGroupsDataset(
        score_files, ["query_id"], lambda qid: None if qid == 3 else qid
    )
    assert dataset.data_size() == 6
    shards = [list(dataset.iter_shard(k, 4)) for k in range(4)]
    # Each row exactly once, row 3 skipped by build_fn
    assert sorted(itertools.chain(*shards)) == [i for i in range(12) if i != 3]


def test_hard_negatives_sampler(score_files):
    samples = lighton.EmbeddingsFineTuningSamples.C(id="x", paths=score_files)
    sampler = HardNegativesSampler.C(samples=samples, num_negatives=4).instance()
    sampler.initialize(np.random.RandomState(0))

    items = list(itertools.islice(sampler.as_dataset().iter_shard(0, 1), 12))
    assert [int(s.query["id"]) for s in items] == list(range(12))
    for sample in items:
        qid = int(sample.query["id"])
        ids = [int(d.document["id"]) for d in sample.documents]
        assert ids[0] == qid * 100
        assert len(set(ids[1:])) == 4
        assert all(qid * 100 < i <= qid * 100 + 10 for i in ids[1:])
        assert [d.score for d in sample.documents] == [1.0] + [0.0] * 4


def test_hard_negatives_sampler_skips_small(score_files):
    samples = lighton.EmbeddingsFineTuningSamples.C(id="x", paths=score_files)
    sampler = HardNegativesSampler.C(samples=samples, num_negatives=11).instance()
    sampler.initialize(np.random.RandomState(0))
    sample = ListwiseDistillationSample(
        IDRecord(id="1"), [ScoredDocument(IDRecord(id=str(i)), 0.0) for i in range(3)]
    )
    assert sampler._sample_docs(sample) is None


def test_interleave_dataset_weights():
    a = InfiniteDataset(IndexedDataset(["a"]))
    b = InfiniteDataset(IndexedDataset(["b"]))
    items = list(
        itertools.islice(InterleaveDataset([a, b], [3, 1]).iter_shard(0, 1), 4000)
    )
    assert items.count("a") / len(items) == pytest.approx(0.75, abs=0.03)


def test_interleaved_sampler(score_files):
    def sampler():
        return HardNegativesSampler.C(
            samples=lighton.EmbeddingsFineTuningSamples.C(id="x", paths=score_files),
            num_negatives=2,
        )

    interleaved = InterleavedSampler.C(samplers=[sampler(), sampler()]).instance()
    interleaved.initialize(np.random.RandomState(0))
    items = list(itertools.islice(interleaved.as_dataset().iter_shard(0, 1), 20))
    assert all(len(s.documents) == 3 for s in items)


def test_listwise_batchwise_collate():
    from xpmir.letor.trainers.batchwise import listwise_batchwise_collate

    def sample(qid, n):
        docs = [ScoredDocument(IDRecord(id=f"{qid}-pos"), 1.0)] + [
            ScoredDocument(IDRecord(id=f"{qid}-neg{i}"), 0.0) for i in range(n)
        ]
        return ListwiseDistillationSample(IDRecord(id=qid), docs)

    batch = listwise_batchwise_collate([sample("a", 2), sample("b", 2)])["records"]
    assert [q["id"] for q in batch._topics] == ["a", "b"]
    assert [d["id"] for d in batch._documents] == [
        "a-pos",
        "a-neg0",
        "a-neg1",
        "b-pos",
        "b-neg0",
        "b-neg1",
    ]
    assert batch.relevances.tolist() == [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    ]
