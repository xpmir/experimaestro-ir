import sys
import torch
import numpy as np
from typing import List
from typing_extensions import TypedDict, ReadOnly
from experimaestro import Param, initializer

from xpm_torch.losses.batchwise import BatchwiseLoss
from xpm_torch.trainers import TrainerContext, LossTrainer

from xpmir.text import TokenizedTexts
from xpmir.letor.records import (
    PairwiseItem,
    ProductItems,
)
from .utils import wrap_collate_with_tokenizer

import logging

logger = logging.getLogger(__name__)


class BatchwiseInputs(TypedDict):
    records: ReadOnly[ProductItems]
    tokenized_records: ReadOnly[TokenizedTexts]


def batchwise_collate(records: List[PairwiseItem]) -> BatchwiseInputs:
    """Collate PairwiseItems into a ProductItems batch with in-batch negatives.

    Builds a relevance matrix where the diagonal (positive docs) = 1
    and off-diagonal (other queries' negatives) = 0.
    """
    batch_size = len(records)
    relevances = torch.cat(
        (torch.eye(batch_size), torch.zeros(batch_size, batch_size)), 1
    )

    batch = ProductItems()
    positives = []
    negatives = []
    for record in records:
        batch.add_topics(record.query)
        positives.append(record.positive)
        negatives.append(record.negative)
    batch.add_documents(*positives)
    batch.add_documents(*negatives)
    batch.set_relevances(relevances)
    return BatchwiseInputs(records=batch, tokenized_records=None)


class BatchwiseTrainer(LossTrainer):
    """Batchwise trainer

    Arguments:

    lossfn: The loss function to use
    sampler: A batchwise sampler
    """

    lossfn: Param[BatchwiseLoss]
    """A batchwise loss function"""

    @initializer
    def initialize(
        self,
        random: np.random.RandomState,
        context: TrainerContext,
    ):
        super().initialize(random, context)
        self.lossfn.initialize(context)

        dataset = self.sampler.as_dataset()

        collate_fn = wrap_collate_with_tokenizer(
            self.model, batchwise_collate, log=logger
        )
        self._create_dataloader(dataset, collate_fn=collate_fn)

    def train_batch(self, inputs: BatchwiseInputs):
        batch = inputs["records"]
        tokenized_records = inputs.get("tokenized_records")

        # Get the next batch and compute the scores for each query/document
        if tokenized_records is not None:
            rel_scores = self.model(batch, tokenized=tokenized_records)
        else:
            rel_scores = self.model(batch)

        if torch.isnan(rel_scores).any() or torch.isinf(rel_scores).any():
            self.logger.error("nan or inf relevance score detected. Aborting.")
            sys.exit(1)

        # Reshape to get the pairs and compute the loss
        batch_scores = rel_scores.reshape(*batch.relevances.shape)
        self.lossfn.process(
            batch_scores, batch.relevances.to(batch_scores.device), self.context
        )


def listwise_batchwise_collate(samples: List) -> BatchwiseInputs:
    """Collate listwise samples (one positive and hard negatives per query)
    into a ProductItems batch, with in-batch negatives.

    The documents of all the samples are scored against all the queries.
    A document is relevant to a query only if it belongs to the query's
    sample and has a positive score (label); the documents of the other
    samples are in-batch negatives.
    """
    batch = ProductItems()
    labels = []
    for sample in samples:
        batch.add_topics(sample.query)
        batch.add_documents(*[doc.document for doc in sample.documents])
        labels.append([float(doc.score > 0) for doc in sample.documents])

    relevances = torch.zeros(len(samples), sum(len(row) for row in labels))
    offset = 0
    for ix, row in enumerate(labels):
        relevances[ix, offset : offset + len(row)] = torch.tensor(row)
        offset += len(row)

    batch.set_relevances(relevances)
    return BatchwiseInputs(records=batch, tokenized_records=None)


class ListwiseBatchwiseTrainer(BatchwiseTrainer):
    """Batchwise trainer for listwise samples (hard negatives + in-batch
    negatives)

    The sampler yields
    :class:`~datamaestro_ir.data.distillation.ListwiseDistillationSample`
    whose documents are scored with relevance labels (e.g.
    :class:`~xpmir.letor.distillation.samplers.HardNegativesSampler`). Each
    query is scored against the documents of all the samples of the batch.
    """

    @initializer
    def initialize(
        self,
        random: np.random.RandomState,
        context: TrainerContext,
    ):
        LossTrainer.initialize(self, random, context)
        self.lossfn.initialize(context)

        dataset = self.sampler.as_dataset()
        collate_fn = wrap_collate_with_tokenizer(
            self.model, listwise_batchwise_collate, log=logger
        )
        self._create_dataloader(dataset, collate_fn=collate_fn)
