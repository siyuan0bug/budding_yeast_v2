"""Axiotis2024 Algorithm 1: representative loss plus squared-distance sensitivity.

No author-specific implementation was located: this is a paper reimplementation.
Native replacement/importance weights and unweighted WOR adaptation are distinct.
"""
import numpy as np
from sklearn.cluster import KMeans
import torch

from ..contracts import SamplingResult
from .regression import queried_losses


def _kmeans_torch(x, clusters, *, seed, device, n_init=10, max_iter=300, tol=1e-4):
    """Exact Euclidean K-Means++ + Lloyd accelerated on GPU/CPU with empty-cluster repair."""
    dev = torch.device(device)
    n, d = x.shape
    x_t = torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32), device=dev)
    x_norm2 = (x_t * x_t).sum(dim=1)
    tol_sq = float(tol) * float(np.mean(np.var(x.astype(np.float64), axis=0)))
    chunk = 4096
    seeds = np.random.SeedSequence(int(seed)).spawn(int(n_init))
    best_inertia = float('inf')
    best_labels = None
    best_centers = None
    try:
        for seq in seeds:
            trial_seed = int(seq.generate_state(1, dtype=np.uint32)[0])
            gen = torch.Generator(device=dev).manual_seed(trial_seed)
            centers = torch.empty((clusters, d), device=dev, dtype=torch.float32)
            chosen = torch.zeros(n, device=dev, dtype=torch.bool)
            first = int(torch.randint(n, (1,), generator=gen, device=dev).item())
            centers[0] = x_t[first]
            chosen[first] = True
            min_d2 = (x_norm2 + (centers[0] * centers[0]).sum() - 2.0 * (x_t @ centers[0])).clamp_min_(0.0).double()
            min_d2[first] = 0.0
            for j in range(1, clusters):
                weights = min_d2.masked_fill(chosen, 0.0)
                total = weights.sum()
                if float(total.item()) > 0.0:
                    r = torch.rand(1, generator=gen, device=dev, dtype=torch.float64) * total
                    idx = int(torch.searchsorted(weights.cumsum(0), r).clamp_max(n - 1).item())
                    if chosen[idx]:
                        avail = torch.nonzero(~chosen, as_tuple=False).squeeze(1)
                        idx = int(avail[torch.randint(len(avail), (1,), generator=gen, device=dev).item()].item())
                else:
                    avail = torch.nonzero(~chosen, as_tuple=False).squeeze(1)
                    idx = int(avail[torch.randint(len(avail), (1,), generator=gen, device=dev).item()].item())
                centers[j] = x_t[idx]
                chosen[idx] = True
                d2_new = (x_norm2 + (centers[j] * centers[j]).sum() - 2.0 * (x_t @ centers[j])).clamp_min_(0.0).double()
                torch.minimum(min_d2, d2_new, out=min_d2)
                min_d2[idx] = 0.0

            labels = torch.empty(n, device=dev, dtype=torch.long)
            point_d2 = torch.empty(n, device=dev, dtype=torch.float32)
            for _ in range(int(max_iter)):
                c_norm2 = (centers * centers).sum(dim=1)
                for st in range(0, n, chunk):
                    ed = min(st + chunk, n)
                    d2 = x_norm2[st:ed, None] + c_norm2[None, :] - 2.0 * (x_t[st:ed] @ centers.T)
                    d2.clamp_min_(0.0)
                    vals, idx = d2.min(dim=1)
                    point_d2[st:ed] = vals
                    labels[st:ed] = idx

                counts = torch.bincount(labels, minlength=clusters)
                new_centers = torch.zeros_like(centers)
                new_centers.index_add_(0, labels, x_t)
                empty = torch.nonzero(counts == 0, as_tuple=False).squeeze(1)
                if empty.numel() > 0:
                    # Relocate empty clusters to farthest points from non-singleton clusters.
                    cand_d2 = point_d2.clone()
                    singleton = counts[labels] <= 1
                    cand_d2[singleton] = -1.0
                    for ec in empty.tolist():
                        far = int(torch.argmax(cand_d2).item())
                        if cand_d2[far].item() < 0.0:
                            # Fallback if all remaining points are singletons.
                            multi = torch.nonzero(counts[labels] > 1, as_tuple=False).squeeze(1)
                            far = int(multi[0].item()) if multi.numel() > 0 else 0
                        old_c = int(labels[far].item())
                        if counts[old_c] > 1:
                            new_centers[old_c] -= x_t[far]
                            counts[old_c] -= 1
                        new_centers[ec] = x_t[far]
                        counts[ec] = 1
                        labels[far] = ec
                        cand_d2[far] = -1.0
                        if counts[old_c] <= 1:
                            cand_d2[labels == old_c] = -1.0

                new_centers /= counts[:, None].clamp_min(1).float()
                shift = float(((new_centers - centers) ** 2).sum(dtype=torch.float64).item())
                centers = new_centers
                if shift <= tol_sq:
                    break

            c_norm2 = (centers * centers).sum(dim=1)
            for st in range(0, n, chunk):
                ed = min(st + chunk, n)
                d2 = x_norm2[st:ed, None] + c_norm2[None, :] - 2.0 * (x_t[st:ed] @ centers.T)
                d2.clamp_min_(0.0)
                vals, idx = d2.min(dim=1)
                point_d2[st:ed] = vals
                labels[st:ed] = idx
            inertia = float(point_d2.double().sum().item())
            if inertia < best_inertia:
                best_inertia = inertia
                best_labels = labels.cpu().numpy()
                best_centers = centers.cpu().numpy()
    finally:
        del x_t, x_norm2
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    return best_labels, best_centers


def distribution(context, clusters=None):
    if context.label_reader is None:
        raise PermissionError('Center-loss sensitivity requires explicit label queries')
    x = context.predictor.features(context.pool, context.sketch_dim, latent=True)
    if clusters is None:
        clusters = min(128, max(2, int(np.sqrt(len(x)))), len(x))
    device = getattr(context, 'device', 'cpu')
    use_torch = str(device).startswith('cuda') or (len(x) * clusters > 2_000_000)
    if use_torch:
        assignments, cluster_centers = _kmeans_torch(
            x, clusters, seed=context.seed, device=device, n_init=10, max_iter=300
        )
    else:
        estimator = KMeans(n_clusters=clusters, random_state=context.seed,
                           n_init=10, max_iter=300).fit(x)
        assignments = estimator.labels_
        cluster_centers = estimator.cluster_centers_

    # Group cluster members in O(n log n) instead of O(n * clusters) scanning.
    order = np.argsort(assignments, kind='mergesort')
    sorted_labels = assignments[order]
    present, starts, counts = np.unique(sorted_labels, return_index=True, return_counts=True)
    representatives = []
    distance = np.zeros(len(x), dtype=np.float64)
    for cluster, start, cnt in zip(present, starts, counts):
        members = order[start:start + cnt]
        xm = x[members].astype(np.float64, copy=False)
        distances = ((xm - cluster_centers[cluster]) ** 2).sum(1)
        best_local = int(np.argmin(distances))
        representative = int(members[best_local])
        representatives.append(representative)
        # Use the actual queried representative as c_i, not an unqueryable mean.
        distance[members] = ((xm - xm[best_local]) ** 2).sum(1)

    # Guarantee distinct representatives up to `clusters` if empty clusters occurred on final assignment.
    if len(representatives) < clusters and len(x) >= clusters:
        rep_set = set(representatives)
        missing = clusters - len(representatives)
        empty_ids = [c for c in range(clusters) if c not in set(present.tolist())]
        cand_order = np.argsort(-distance, kind='stable')
        promoted = [int(i) for i in cand_order if int(i) not in rep_set][:missing]
        for c_id, rep in zip(empty_ids, promoted):
            assignments[rep] = c_id
            distance[rep] = 0.0
            representatives.append(rep)
        present = np.r_[present, np.asarray(empty_ids[:len(promoted)], dtype=present.dtype)]

    loss_by_cluster = np.zeros(clusters, dtype=np.float64)
    center_loss, loss_metric = queried_losses(context, representatives)
    loss_by_cluster[present] = center_loss
    # Axiotis2024 Appendix C.2: calibrate Holder constant lambda to the active
    # embedding distance scale so lambda * median(dist) matches 0.1 * median(loss),
    # and apply a gentle floor (0.1 * median(loss)) to prevent near-zero p_i explosions.
    pos_loss = center_loss[center_loss > 0.0]
    pos_dist = distance[distance > 0.0]
    med_loss = float(np.median(pos_loss)) if len(pos_loss) else 0.0
    med_dist = float(np.median(pos_dist)) if len(pos_dist) else 0.0
    holder_ratio = 0.1
    holder = float(holder_ratio * med_loss / med_dist) if (med_loss > 0.0 and med_dist > 0.0) else holder_ratio
    loss_floor = 0.1 * med_loss
    base_loss = np.maximum(loss_by_cluster[assignments], loss_floor) if loss_floor > 0.0 else loss_by_cluster[assignments]
    scores = base_loss + holder * distance
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Invalid clustering-sensitivity scores')
    if scores.sum() == 0:
        probabilities = np.full(len(scores), 1 / len(scores))
        degeneracy = 'all scores zero; uniform proposal'
    else:
        probabilities = scores / scores.sum()
        degeneracy = None
    return probabilities, representatives, dict(holder=holder, holder_ratio=holder_ratio,
        loss_floor=loss_floor, median_center_loss=med_loss, median_distance_sq=med_dist,
        center_loss_metric=loss_metric,
        center_queries=context.pool.ids[representatives].tolist(), degeneracy=degeneracy)


def select(context, budget, name):
    probabilities, representatives, details = distribution(context)
    scores = probabilities
    holder = details["holder"]
    loss_metric = details["center_loss_metric"]
    degeneracy = details["degeneracy"]
    rng = np.random.default_rng(context.seed)
    native = name == 'clustering_sensitivity'
    if native:
        draws = rng.choice(len(scores), size=budget, replace=True, p=probabilities)
        indices, multiplicity = np.unique(draws, return_counts=True)
        # Uniform minibatches over unique rows estimate the native weighted
        # full-universe MEAN risk: (1/(m*n))*sum_draw loss_i/p_i.
        weights = len(indices) * multiplicity / (budget * len(scores) * probabilities[indices])
    else:
        # This is explicitly an unweighted, without-replacement task adaptation;
        # marginal draw probabilities are NOT inclusion probabilities.
        positive = np.flatnonzero(probabilities > 0)
        take = min(budget, len(positive))
        indices = rng.choice(len(scores), size=take, replace=False, p=probabilities)
        if take < budget:
            zeros = np.flatnonzero(probabilities == 0)
            indices = np.r_[indices, rng.choice(zeros, budget - take, replace=False)]
        weights = None
        draws = indices
        multiplicity = np.ones(len(indices), dtype=int)
    return SamplingResult(context.pool.ids[indices], weights=weights,
        probabilities=probabilities[indices], diagnostics=dict(
            source='Axiotis2024 Algorithm1 and experimental representative-center adaptation',
            source_type='paper_reimplementation', embedding='projected FNO last hidden layer',
            center_loss_metric=loss_metric,
            z=2, holder_lambda=holder, representative_queries=context.pool.ids[representatives].tolist(),
            draw_slots=int(budget), unique_draw_inputs=len(indices), replacement=native,
            draw_ids=context.pool.ids[draws].tolist(), multiplicity=multiplicity.tolist(),
            draw_probability=probabilities[indices].tolist(), degeneracy=degeneracy,
            weights='linear native importance weights' if native else 'unweighted WOR adaptation; no unbiasedness claim'))
