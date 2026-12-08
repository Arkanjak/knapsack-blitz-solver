import os
import sys
from bisect import bisect_right

_cache = {}


def _setup(top, bits):
    """Packed-field constants for fields 0..top, each `bits` wide.

    Returns (ones, guard, full): ones has the low bit of every field set,
    guard has the high bit of every field set, full masks all fields.
    Field values always stay below 2**(bits-1), so the guard bit is free
    to carry the per-field comparison result without cross-field borrows.
    """
    key = (top, bits)
    got = _cache.get(key)
    if got is None:
        ones = 1
        k = 1
        while k <= top:
            ones |= ones << (k * bits)
            k *= 2
        full = (1 << ((top + 1) * bits)) - 1
        ones &= full
        got = (ones, ones << (bits - 1), full)
        _cache[key] = got
    return got


def _dp_capacity(pairs, cap, total_value):
    """Exact DP over capacities, all capacities packed into one big int.

    dp field c holds the best value using weight at most c (monotone),
    so the answer is simply field `cap`.  Adding the item value before
    shifting by its weight keeps the low fields zero, where they lose
    the per-field maximum against the previous dp.
    """
    bits = total_value.bit_length() + 1
    ones, guard, full = _setup(cap, bits)
    items = [(w * bits, v * ones) for w, v in pairs]
    dp = 0
    bm1 = bits - 1
    for shift, vo in items:
        t = ((dp + vo) << shift) & full
        mh = ((t | guard) - dp) & guard
        dp ^= (t ^ dp) & (mh - (mh >> bm1))
    return (dp >> (cap * bits)) & ((1 << bits) - 1)


def _dp_value(pairs, cap, total_value, max_w):
    """Exact DP over values, packed the same way.

    Field v encodes the lightest weight achieving value v as a biased
    remaining capacity: stored = max_w + 1 + (cap - min_weight) for a
    reachable value, max_w for unreachable.  Taking an item subtracts
    its weight; a candidate that would overfill lands at or below the
    unreachable mark and loses the per-field maximum, and no field ever
    borrows from its neighbour because every stored field is at least
    max_w and every subtracted weight is at most max_w.
    """
    bits = (max_w + cap + 1).bit_length() + 1
    ones, guard, full = _setup(total_value, bits)
    items = [(v * bits, w * ones) for w, v in pairs]
    dp = max_w * ones + cap + 1
    bm1 = bits - 1
    for shift, wo in items:
        t = ((dp - wo) << shift) & full
        mh = ((t | guard) - dp) & guard
        dp ^= (t ^ dp) & (mh - (mh >> bm1))
    # Highest field that is reachable (stored above the unreachable mark).
    mh = ((dp | guard) - (max_w + 1) * ones) & guard
    return (mh.bit_length() - 1 - bm1) // bits


def _meet_in_middle(pairs, cap):
    """Horowitz-Sahni: enumerate both halves as packed (weight, value)
    ints, prune the second half to its Pareto frontier, then match
    every first-half subset against the best frontier entry that fits.
    Values fit under 2**34 because a half holds at most 17 items of
    value at most 10**9 in the cases this method is chosen for.
    """
    half = len(pairs) // 2
    first = [0]
    for w, v in pairs[:half]:
        d = (w << 34) | v
        first += [p + d for p in first]
    second = [0]
    for w, v in pairs[half:]:
        d = (w << 34) | v
        second += [p + d for p in second]
    second.sort()
    mask = (1 << 34) - 1
    fw = []
    fv = []
    best = -1
    for p in second:
        w = p >> 34
        if w > cap:
            break
        v = p & mask
        if v > best:
            best = v
            fw.append(w)
            fv.append(v)
    ans = 0
    br = bisect_right
    for p in first:
        w = p >> 34
        if w <= cap:
            cand = (p & mask) + fv[br(fw, cap - w) - 1]
            if cand > ans:
                ans = cand
    return ans


def _reduce(pairs, cap):
    """Keep only the best cap//w items of each weight w: no solution can
    take more than cap//w items of that weight, and among those it
    would always take the most valuable ones."""
    buckets = [[] for _ in range(cap + 1)]
    for w, v in pairs:
        buckets[w].append(v)
    out = []
    for w in range(1, cap + 1):
        vs = buckets[w]
        if vs:
            vs.sort(reverse=True)
            out += [(w, v) for v in vs[:cap // w]]
    return out


def _solve(ws, vs, cap):
    if sum(ws) <= cap:
        return sum(vs)
    if cap <= 4096 and len(ws) > 6 * (cap + 1):
        # Many items, small capacity: bucket by weight straight from the
        # raw lists and keep only the best cap//w values per weight.
        # The capacity DP is then tiny, and no pair list or totals over
        # every item are needed.  Exact for the same reason as _reduce.
        buckets = [[] for _ in range(cap + 1)]
        for w, v in zip(ws, vs):
            if w <= cap and v:
                buckets[w].append(v)
        pairs = []
        total_v = 0
        for w in range(1, cap + 1):
            bvs = buckets[w]
            if bvs:
                bvs.sort(reverse=True)
                keep = bvs[:cap // w]
                total_v += sum(keep)
                pairs += [(w, v) for v in keep]
        if not pairs:
            return 0
        return _dp_capacity(pairs, cap, total_v)
    pairs = [(w, v) for w, v in zip(ws, vs) if w <= cap and v]
    if not pairs:
        return 0
    pw, pv = zip(*pairs)
    total_w = sum(pw)
    total_v = sum(pv)
    if total_w <= cap:
        return total_v
    n = len(pairs)
    max_w = max(pw)
    # Estimated packed-DP work is items * fields * field width; the
    # meet-in-the-middle estimate is calibrated in the same units.
    cap_cost = n * (cap + 1) * (total_v.bit_length() + 1)
    val_cost = n * (total_v + 1) * ((max_w + cap + 1).bit_length() + 1)
    if n <= 34 and (1 << (n // 2)) * 2200 < cap_cost and \
            (1 << (n // 2)) * 2200 < val_cost:
        return _meet_in_middle(pairs, cap)
    if cap_cost <= val_cost:
        if cap <= 4096 and n > 6 * (cap + 1):
            pairs = _reduce(pairs, cap)
            total_v = sum(v for w, v in pairs)
        return _dp_capacity(pairs, cap, total_v)
    return _dp_value(pairs, cap, total_v, max_w)


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    name = None
    for cand in names:
        if cand.endswith(".in"):
            name = cand
            break
    if name is None:
        data = sys.stdin.buffer.read()
        out_path = None
    else:
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        out_path = "/output/" + name[:-3] + ".out"
    nums = list(map(int, data.split()))
    answers = []
    if nums:
        pos = 1
        for _ in range(nums[0]):
            n = nums[pos]
            cap = nums[pos + 1]
            pos += 2
            ws = nums[pos:pos + 2 * n:2]
            vs = nums[pos + 1:pos + 2 * n:2]
            pos += 2 * n
            answers.append(str(_solve(ws, vs, cap)))
    text = "\n".join(answers)
    if text:
        text += "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
