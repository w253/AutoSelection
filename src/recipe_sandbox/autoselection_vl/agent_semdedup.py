import hashlib
import logging
import struct
import sys
import time
from base64 import b64decode, b64encode
from collections import OrderedDict
from copy import deepcopy

import numpy as np
from recipe_sandbox.operators.deduplication import SemDeDupOperator
from recipe_sandbox.scoring.sparse_features import get_sparse_features
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize


class FrozenFeatureVector(tuple):
    __slots__ = ()

    def __deepcopy__(self, memo):
        return self


def feature_signature(samples, clusters):
    digest = hashlib.sha256(struct.pack("<Q", clusters))
    for sample in samples:
        identifier = sample.sample_id.encode("utf-8")
        digest.update(struct.pack("<Q", len(identifier)))
        digest.update(identifier)
        features = get_sparse_features(sample)
        indices = np.asarray(
            features["indices"] if features and features.get("indices") else [], dtype="<i8"
        )
        values = np.asarray(features["values"] if indices.size else [], dtype="<f4")
        digest.update(struct.pack("<QQ", indices.size, values.size))
        digest.update(indices.tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _matrix(samples):
    features = [get_sparse_features(sample) for sample in samples]
    if all((not f or isinstance(f["indices"], FrozenFeatureVector) for f in features)):
        valid = [i for i, f in enumerate(features) if f and f["indices"]]
        if not valid:
            return (None, valid)
        offsets = np.zeros(len(valid) + 1, dtype=np.int64)
        np.cumsum([len(features[i]["indices"]) for i in valid], out=offsets[1:])
        indices = np.empty(offsets[-1], dtype=np.int32)
        values = np.empty(offsets[-1], dtype=np.float32)
        for row, i in enumerate(valid):
            section = slice(offsets[row], offsets[row + 1])
            indices[section] = features[i]["indices"]
            values[section] = features[i]["values"]
        matrix = sparse.csr_matrix(
            (values, indices, offsets), shape=(len(valid), int(indices.max()) + 1)
        )
        matrix.sum_duplicates()
        return (normalize(matrix, copy=False), valid)
    rows = []
    cols = []
    values = []
    valid = []
    for i, sample in enumerate(samples):
        feature = get_sparse_features(sample)
        if feature and feature.get("indices"):
            rows.extend([len(valid)] * len(feature["indices"]))
            cols.extend(feature["indices"])
            values.extend(feature["values"])
            valid.append(i)
    matrix = (
        normalize(
            sparse.csr_matrix(
                (np.asarray(values, dtype=np.float32), (rows, cols)),
                shape=(len(valid), max(cols, default=0) + 1),
            )
        )
        if valid
        else None
    )
    return (matrix, valid)


def _size(value, seen=None):
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if sparse.issparse(value):
        return size + sum((_size(a, seen) for a in (value.data, value.indices, value.indptr)))
    if isinstance(value, np.ndarray):
        return size + (value.nbytes if value.base is not None else 0)
    if isinstance(value, dict):
        return size + sum((_size(k, seen) + _size(v, seen) for k, v in value.items()))
    if isinstance(value, (tuple, list)):
        return size + sum((_size(v, seen) for v in value))
    return size


class ClusterCache:

    def __init__(self, clusters, pool, seed, max_cache_bytes, max_summary_bytes, block_size):
        self.block_size = block_size
        self.seed = seed
        if max_cache_bytes < 0 or max_summary_bytes < 0:
            raise ValueError("Cache budgets must be nonnegative")
        self.clusters = clusters
        self.max_cache_bytes = max_cache_bytes
        self.max_summary_bytes = max_summary_bytes
        self.entries = OrderedDict()
        self.summaries = OrderedDict()
        self.entry_sizes = {}
        self.summary_sizes = {}
        self._pool = None
        self._pool_signature = None
        self._pool_matrix = None
        if pool is not None:
            self.bind_pool(pool)

    def bind_pool(self, samples):
        samples = list(samples)
        if len({s.sample_id for s in samples}) != len(samples):
            raise ValueError("SemDeDup pool IDs must be unique")
        matrix, valid = _matrix(samples)
        positions = {index: row for row, index in enumerate(valid)}
        records = {}
        for i, sample in enumerate(samples):
            feature = get_sparse_features(sample)
            data = (
                deepcopy((feature["indices"], feature["values"]))
                if feature and feature.get("indices")
                else None
            )
            zero_bytes = (
                np.asarray(data[1], dtype="<f4").tobytes()
                if data and any((v == 0 for v in data[1]))
                else None
            )
            records[sample.sample_id] = (
                data,
                positions.get(i),
                max(data[0]) + 1 if data else 0,
                zero_bytes,
            )
        self._pool_signature = feature_signature(samples, self.clusters)
        self._pool = records
        self._pool_matrix = matrix
        self.entries.clear()
        self.summaries.clear()
        self.entry_sizes.clear()
        self.summary_sizes.clear()

    def signature(self, samples):
        if self._pool is not None:
            for sample in samples:
                record = self._pool.get(sample.sample_id)
                if record is None:
                    break
                feature = get_sparse_features(sample)
                data = (
                    (feature["indices"], feature["values"])
                    if feature and feature.get("indices")
                    else None
                )
                if data != record[0]:
                    break
                if (
                    record[3] is not None
                    and data[1] is not record[0][1]
                    and (np.asarray(data[1], dtype="<f4").tobytes() != record[3])
                ):
                    break
            else:
                return (self.clusters, self._pool_signature, tuple((s.sample_id for s in samples)))
        return feature_signature(samples, self.clusters)

    def _store(self, cache, sizes, signature, value, budget):
        cache.pop(signature, None)
        sizes.pop(signature, None)
        size = _size((signature, value))
        if size <= budget:
            cache[signature] = value
            sizes[signature] = size
        while sum(sizes.values()) > budget:
            oldest, _ = cache.popitem(last=False)
            sizes.pop(oldest)

    def prepare(self, samples):
        """Reuse a clustering only for the same ordered feature signature."""
        signature = self.signature(samples)
        if signature in self.entries:
            self.entries.move_to_end(signature)
            return (self.entries[signature], True, 0.0)
        started = time.perf_counter()
        if isinstance(signature, tuple):
            records = [self._pool[s.sample_id] for s in samples]
            valid = [i for i, record in enumerate(records) if record[1] is not None]
            rows = np.asarray([records[i][1] for i in valid], dtype=np.intp)
            width = max((records[i][2] for i in valid), default=1)
            matrix = self._pool_matrix[rows, :width] if valid else None
        else:
            rows = None
            width = None
            matrix, valid = _matrix(samples)
        built = time.perf_counter()
        k = min(self.clusters, len(valid))
        labels = (
            MiniBatchKMeans(n_clusters=k, random_state=self.seed, n_init=1).fit_predict(matrix)
            if k > 1
            else np.zeros(len(valid), dtype=int)
        )
        fitted = time.perf_counter()
        entry = dict(
            matrix=matrix if rows is None else None,
            rows=rows,
            width=width,
            valid=valid,
            groups=[np.flatnonzero(labels == i) for i in range(k)],
            similarities=None,
        )
        self._store(self.entries, self.entry_sizes, signature, entry, self.max_cache_bytes)
        logging.getLogger(__name__).info(
            "SemDedup cold rows=%d nnz=%d matrix=%.2fs kmeans=%.2fs groups_and_cache=%.2fs",
            len(samples),
            matrix.nnz if matrix is not None else 0,
            built - started,
            fitted - built,
            time.perf_counter() - fitted,
        )
        return (entry, False, time.perf_counter() - started)

    def group_matrix(self, entry, members):
        if entry["rows"] is None:
            return entry["matrix"][members]
        return self._pool_matrix[entry["rows"][members], : entry["width"]]

    def similarities(self, samples):
        started = time.perf_counter()
        entry, hit, _ = self.prepare(samples)
        prepared = time.perf_counter()
        if entry["similarities"] is None:
            values = [None] * len(samples)
            for members in entry["groups"]:
                matrix = self.group_matrix(entry, members)
                for start in range(0, len(members), self.block_size):
                    block = (
                        matrix[start : start + self.block_size]
                        @ matrix[: start + self.block_size].T
                    ).toarray()
                    for offset, row in enumerate(block):
                        j = start + offset
                        if j:
                            values[entry["valid"][members[j]]] = float(row[:j].max())
            entry["similarities"] = values
            self._store(
                self.entries, self.entry_sizes, self.signature(samples), entry, self.max_cache_bytes
            )
        logging.getLogger(__name__).info(
            "SemDedup diagnostic rows=%d group_cache_hit=%s prepare=%.2fs similarity_and_cache=%.2fs",
            len(samples),
            hit,
            prepared - started,
            time.perf_counter() - prepared,
        )
        return entry["similarities"]

    def summary(self, samples, edges, quantiles):
        signature = (self.signature(samples), tuple(edges), tuple(quantiles))
        if signature in self.summaries:
            self.summaries.move_to_end(signature)
            return deepcopy(self.summaries[signature])
        values = [v for v in self.similarities(samples) if v is not None]
        result = dict(
            size=len(samples),
            observed=len(values),
            missing=len(samples) - len(values),
            quantiles=np.quantile(values, quantiles).tolist() if values else None,
            histogram=np.histogram(values, bins=edges)[0].tolist() if edges else [],
        )
        self._store(self.summaries, self.summary_sizes, signature, result, self.max_summary_bytes)
        return deepcopy(result)


def decision_distributions(traces, edges, quantiles):
    summaries = []
    for step in traces:
        if step["operator"] != "semdedup":
            continue
        trace = step["trace"]
        encoded = trace["notes"].get("decision_cosines_f32le")
        if encoded is None:
            continue
        raw = np.frombuffer(b64decode(encoded), dtype="<f4").astype(float)
        threshold = trace["cost"]["extra"]["cosine_threshold"]
        values = np.clip(raw, -1.0, 1.0)
        stats = trace["stats"]
        summaries.append(
            dict(
                step=step["step_index"],
                threshold=threshold,
                above=int(np.count_nonzero(raw >= threshold)),
                size=stats["input_samples"],
                kept=stats["output_samples"],
                removed=stats["input_samples"] - stats["output_samples"],
                observed=len(values),
                missing=stats["input_samples"] - len(values),
                quantiles=np.quantile(values, quantiles).tolist() if values.size else None,
                histogram=np.histogram(values, bins=edges)[0].tolist(),
            )
        )
    return summaries


class CachedSemDedup(SemDeDupOperator):

    def transform(self, dataset):
        """Remove similar samples within each cluster in input order."""
        entry, hit, seconds = self.cluster_cache.prepare(dataset)
        started = time.perf_counter()
        kept = set()
        threshold = float(self.config["cosine_threshold"])
        observed = []
        for members in entry["groups"]:
            matrix = self.cluster_cache.group_matrix(entry, members)
            retained = []
            for start in range(0, len(members), self.cluster_cache.block_size):
                block = (
                    matrix[start : start + self.cluster_cache.block_size]
                    @ matrix[: start + self.cluster_cache.block_size].T
                ).toarray()
                for offset, row in enumerate(block):
                    j = start + offset
                    if retained:
                        maximum = float(row[retained].max())
                        observed.append(maximum)
                        if maximum >= threshold:
                            continue
                    retained.append(j)
                    kept.add(entry["valid"][members[j]])
        valid = set(entry["valid"])
        self._trace.notes.update(dedup_strategy="semdedup_sae_clustering", cluster_cache_hit=hit)
        self._trace.notes["decision_cosines_f32le"] = b64encode(
            np.asarray(observed, dtype="<f4").tobytes()
        ).decode("ascii")
        self._trace.cost.extra.update(
            cluster_seconds=seconds,
            cosine_seconds=time.perf_counter() - started,
            num_clusters=len(entry["groups"]),
            cosine_threshold=threshold,
            duplicates_removed=len(valid) - len(kept),
        )
        return [s for i, s in enumerate(dataset) if i not in valid or i in kept]
