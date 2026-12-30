import math

from rapidfuzz.distance import Levenshtein

__all__ = ["merge_strings", "merge_multi_strings", "exact_overlaps"]


def merge_strings(a: str, b: str, overlap_ratio: float) -> str:
    overlap_ratio = min(max(overlap_ratio, 0.0), 1.0)
    if min(len(a), len(b)) <= 1:
        return a + b

    a_crop, b_crop = a[:-1], b[1:]
    max_overlap = min(len(a_crop), len(b_crop))
    expected = len(b) * overlap_ratio - 2

    best_cost, best_i, best_j, best_dist = max(expected, 0.0) + 1.0, 0, 0, math.inf

    for i in sorted(range(1, max_overlap + 1), key=lambda n: (abs(n - expected), -n)):
        length_cost = abs(i - expected)
        if length_cost > best_cost:
            break
        for j in range(max(1, i - 2), min(len(b_crop), i + 2) + 1):
            fixed_cost = length_cost + 0.25 * abs(i - j)
            cutoff = min(math.floor(0.8 * max(i, j)), math.floor(best_cost - fixed_cost))
            if cutoff < abs(i - j):
                continue
            dist = Levenshtein.distance(a_crop[-i:], b_crop[:j], score_cutoff=cutoff)
            if dist > cutoff:
                continue
            cost = dist + fixed_cost
            if cost < best_cost or (cost == best_cost and (dist, -i) < (best_dist, -best_i)):
                best_cost, best_i, best_j, best_dist = cost, i, j, dist

    if best_i == 0:
        return a + b if len(b) * overlap_ratio < 1 else a_crop + b_crop

    tail, head = a_crop[-best_i:], b_crop[:best_j]
    cuts = [(0, 0)]
    for op in Levenshtein.opcodes(tail, head):
        if op.tag == "equal":
            cuts.extend((op.src_start + t, op.dest_start + t) for t in range(1, op.src_end - op.src_start + 1))
        else:
            cuts.append((op.src_end, op.dest_end))
    cut_a, cut_b = min(cuts, key=lambda c: abs(c[0] + c[1] - (best_i + best_j) / 2))
    return a_crop[: len(a_crop) - best_i] + tail[:cut_a] + head[cut_b:] + b_crop[best_j:]


def merge_multi_strings(
    seq_list: list[str], overlap_ratio: float, last_overlap_ratio: float, overlaps: dict[int, int] | None = None
) -> str:
    if not seq_list:
        return ""
    result = seq_list[0]
    for i in range(1, len(seq_list)):
        text_b = seq_list[i]
        ratio = last_overlap_ratio if i == len(seq_list) - 1 else overlap_ratio
        length = (overlaps or {}).get(i - 1)
        if length is not None and length in exact_overlaps(result, text_b):
            result = result[: len(result) - 1 - length] + text_b[1:]
        else:
            result = merge_strings(result, text_b, ratio)
    return result


def exact_overlaps(a: str, b: str) -> list[int]:
    a_crop, b_crop = a[:-1], b[1:]
    return [n for n in range(1, min(len(a_crop), len(b_crop)) + 1) if a_crop[-n:] == b_crop[:n]]
