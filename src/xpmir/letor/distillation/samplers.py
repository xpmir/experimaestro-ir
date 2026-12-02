from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional
import numpy as np

from experimaestro import Param, field
from xpmir.rankers import ScoredDocument
from xpm_torch.datasets import (
    FileShardedDataset,
    LineFileDataset,
    QueryGroupedFileDataset,
    InfiniteDataset,
    ShardedIterableDataset,
    TransformDataset,
)
from xpm_torch.base import Sampler

# Re-export data types from datamaestro_ir
from datamaestro_ir.data.distillation import (  # noqa: F401
    PairwiseDistillationSample,
    PairwiseDistillationSamples,
    PairwiseDistillationSamplesTSV,
    ListwiseDistillationSample,
    ListwiseDistillationSamples,
    ListwiseDistillationSamplesTSV,
    ListwiseDistillationSamplesTSVWithAnnotations,
)

try:
    from datamaestro_ir.data.lighton import EmbeddingsFineTuningSamples
except ImportError:  # datamaestro-ir without embeddings-fine-tuning
    EmbeddingsFineTuningSamples = None


# --- Add as_dataset methods to datamaestro_ir types ---


def _pairwise_tsv_as_dataset(self) -> ShardedIterableDataset:
    """Returns a LineFileDataset that yields PairwiseDistillationSample."""
    return InfiniteDataset(LineFileDataset(self.path, self._parse_line))


PairwiseDistillationSamplesTSV.as_dataset = _pairwise_tsv_as_dataset


def _listwise_tsv_as_dataset(self) -> ShardedIterableDataset:
    """Returns a QueryGroupedFileDataset that yields ListwiseDistillationSample."""
    return InfiniteDataset(
        QueryGroupedFileDataset(
            self.path,
            self._parse_trec_line,
            self._build_group,
            top_k=self.top_k,
        )
    )


ListwiseDistillationSamplesTSV.as_dataset = _listwise_tsv_as_dataset


class ParquetRowGroupsDataset(FileShardedDataset):
    """Iterates over the rows of parquet files, sharded by row groups

    ``build_fn`` is called with the values of ``columns`` for each row, and
    returns a sample (or None to skip the row). Positions (for resuming)
    are global row group indices.
    """

    def __init__(
        self,
        paths: List[Path],
        columns: List[str],
        build_fn: Callable[..., Any],
        batch_size: int = 1_000,
    ):
        super().__init__()
        import pyarrow.parquet as pq

        self.paths = [Path(p) for p in paths]
        self.columns = columns
        self.build_fn = build_fn
        self.batch_size = batch_size
        # (file index, row group index within the file)
        self.row_groups = [
            (file_ix, rg)
            for file_ix, path in enumerate(self.paths)
            for rg in range(pq.ParquetFile(path).metadata.num_row_groups)
        ]
        self._position = 0

    def data_size(self) -> int:
        return len(self.row_groups)

    def position(self) -> int:
        return self._position

    def iter_from(self, start: int, end: int) -> Iterator:
        import pyarrow.parquet as pq

        files = {}
        for ix in range(start, end):
            self._position = ix
            file_ix, rg = self.row_groups[ix]
            if file_ix not in files:
                files[file_ix] = pq.ParquetFile(self.paths[file_ix])
            for batch in files[file_ix].iter_batches(
                batch_size=self.batch_size, row_groups=[rg], columns=self.columns
            ):
                values = [batch.column(c).to_pylist() for c in self.columns]
                for row in zip(*values):
                    sample = self.build_fn(*row)
                    if sample is not None:
                        yield sample
        self._position = end


def _embeddings_fine_tuning_as_dataset(self) -> ShardedIterableDataset:
    """Returns a dataset yielding ListwiseDistillationSample (IDs, positive
    first, then the negatives)"""
    return InfiniteDataset(
        ParquetRowGroupsDataset(
            self.paths, ["query_id", "document_ids", "scores"], self._build_sample
        )
    )


if EmbeddingsFineTuningSamples is not None:
    EmbeddingsFineTuningSamples.as_dataset = _embeddings_fine_tuning_as_dataset


# --- Sampler classes ---


class DistillationPairwiseSampler(Sampler):
    """Just loops over samples"""

    samples: Param[PairwiseDistillationSamples]

    def initialize(self, random: np.random.RandomState):
        super().initialize(random)

    def as_dataset(self) -> ShardedIterableDataset:
        """Returns the underlying dataset for use with StatefulDataLoader."""
        return self.samples.as_dataset()


class DistillationListwiseSampler(Sampler):
    """Just loops over samples"""

    samples: Param[ListwiseDistillationSamples]

    def initialize(self, random: Optional[np.random.RandomState]):
        super().initialize(random)

    def as_dataset(self) -> ShardedIterableDataset:
        """Returns the underlying dataset for use with StatefulDataLoader."""
        return self.samples.as_dataset()


class DistillationNegativesSampler(DistillationListwiseSampler):
    """Samples only ``passages_per_query`` documents per query.

    Skips queries that have no relevant document in the retrieved set.

    - Needs relevance judgements to ensure sampling one positive and
      (passages_per_query - 1) negatives per query.
    - Uses ScoredDocument to store relevance labels.
      Note: ignores any scores from the original dataset.
    """

    samples: Param[ListwiseDistillationSamplesTSVWithAnnotations]
    passages_per_query: Param[int] = field(default=8)

    def _sample_docs(self, item):
        qrel = self.samples.qrels_dict.get(item.query["id"], set())
        negatives = []
        positives = []

        for doc in item.documents:
            if doc.document["id"] in qrel:
                positives.append(ScoredDocument(doc.document, score=1))
            else:
                negatives.append(ScoredDocument(doc.document, score=0))

        if not positives:  # this will be skipped by TransformDataset.iter_shard
            return

        # if we have positives, return one per positive doc
        sampled_negatives = [
            negatives[idx]
            for idx in self.random.choice(len(negatives), self.passages_per_query - 1)
        ]

        # return positive document fist and then
        return ListwiseDistillationSample(
            query=item.query, documents=[positives[0]] + sampled_negatives
        )

    def initialize(self, random: Optional[np.random.RandomState]):
        super().initialize(random)

    def as_dataset(self) -> ShardedIterableDataset:
        """Returns the underlying dataset for use with StatefulDataLoader."""
        return TransformDataset(self.samples.as_dataset(), transform=self._sample_docs)


class HardNegativesSampler(DistillationListwiseSampler):
    """Samples a positive and ``num_negatives`` hard negatives per query

    The source samples must have the positive document first, followed by
    the candidate negatives (e.g.
    :class:`~datamaestro_ir.data.lighton.EmbeddingsFineTuningSamples`).
    Negatives are drawn uniformly (without replacement), queries with fewer
    candidates are skipped. Scores are replaced by binary labels (1 for the
    positive, 0 for negatives), as expected by
    :class:`~xpmir.letor.distillation.listwise.ListwiseInfoNCE`.
    """

    num_negatives: Param[int] = field(default=7)
    """Number of negatives per query"""

    def _sample_docs(self, item: ListwiseDistillationSample):
        positive, candidates = item.documents[0], item.documents[1:]
        if len(candidates) < self.num_negatives:
            return None

        indices = self.random.choice(len(candidates), self.num_negatives, replace=False)
        return ListwiseDistillationSample(
            query=item.query,
            documents=[ScoredDocument(positive.document, 1.0)]
            + [ScoredDocument(candidates[ix].document, 0.0) for ix in indices],
        )

    def as_dataset(self) -> ShardedIterableDataset:
        return TransformDataset(self.samples.as_dataset(), transform=self._sample_docs)


class InterleaveDataset(ShardedIterableDataset):
    """Randomly interleaves (infinite) datasets: each item comes from dataset
    ``i`` with probability proportional to ``weights[i]``.

    Stops when one dataset is exhausted (use infinite datasets).
    """

    def __init__(
        self,
        datasets: List[ShardedIterableDataset],
        weights: List[float],
        seed: int = 0,
    ):
        super().__init__()
        assert len(datasets) == len(weights)
        self.datasets = datasets
        total = float(sum(weights))
        self.probabilities = [w / total for w in weights]
        self.seed = seed

    def iter_shard(self, shard_id: int, num_shards: int) -> Iterator:
        random = np.random.default_rng((self.seed, shard_id))
        iterators = [d.iter_shard(shard_id, num_shards) for d in self.datasets]
        while True:
            ix = random.choice(len(iterators), p=self.probabilities)
            try:
                yield next(iterators[ix])
            except StopIteration:
                return

    def state_dict(self) -> Dict[str, Any]:
        return {"datasets": [d.state_dict() for d in self.datasets]}

    def load_state_dict(self, state: Dict[str, Any]):
        for d, s in zip(self.datasets, state.get("datasets", [])):
            d.load_state_dict(s)


class InterleavedSampler(Sampler):
    """Randomly interleaves samples from several samplers (with weights)"""

    samplers: Param[List[Sampler]]
    """The samplers (their datasets should be infinite)"""

    weights: Param[Optional[List[float]]] = field(default=None, ignore_default=True)
    """Sampling weights (uniform if not given)"""

    def initialize(self, random: Optional[np.random.RandomState]):
        super().initialize(random)
        for sampler in self.samplers:
            sampler.initialize(np.random.RandomState(self.random.randint(0, 2**31)))
        self._seed = int(self.random.randint(0, 2**31))

    def as_dataset(self) -> ShardedIterableDataset:
        weights = self.weights or [1.0] * len(self.samplers)
        return InterleaveDataset(
            [sampler.as_dataset() for sampler in self.samplers], weights, self._seed
        )
