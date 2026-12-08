"""Exact 0/1 knapsack batch solver, tuned for speed.

Every case is guaranteed to meet at least one of four bounds, so the
solver prices three exact methods per case and runs the cheapest:
a capacity DP, a value DP, or meet-in-the-middle.  The all-fit case
is answered by C-speed sums before any of them.  Both DPs update a
whole row slice at a time with map(), which keeps the inner loop in C.
"""

import os
from bisect import bisect_right

INF = 1 << 62


def capacity_dp(pairs, cap):
    # Heaviest first: each slice update is cap+1-w long, so big w is cheap.
    pairs.sort(reverse=True)
    dp = [0] * (cap + 1)
    for w, v in pairs:
        if w <= cap:
            dp[w:] = list(map(max, dp[w:], [x + v for x in dp[:cap + 1 - w]]))
    return dp[cap]


def value_dp(pairs, cap, total_v):
    # dp[x] = lightest weight achieving value exactly x (INF if impossible).
    # Smallest values first and a growing reachable ceiling: after k
    # items no value above the running sum is reachable, so each slice
    # update stays as short as the items seen so far allow.
    pairs.sort(key=lambda p: p[1])
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    reach = 0
    for w, v in pairs:
        reach += v
        dp[v:reach + 1] = list(map(min, dp[v:reach + 1],
                                   [x + w for x in dp[:reach + 1 - v]]))
    for x in range(total_v, -1, -1):
        if dp[x] <= cap:
            return x
    return 0


def subsets(items, cap):
    subs = [(0, 0)]
    for w, v in items:
        subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= cap]
    return subs


def meet_middle(pairs, cap):
    half = len(pairs) // 2
    left = subsets(pairs[:half], cap)
    # Pareto frontier of the left half: weight up, best value strictly up.
    left.sort()
    fw = []
    fv = []
    best = -1
    for w, v in left:
        if v > best:
            fw.append(w)
            fv.append(v)
            best = v
    ans = fv[-1]
    for w, v in subsets(pairs[half:], cap):
        i = bisect_right(fw, cap - w) - 1
        cand = v + fv[i]
        if cand > ans:
            ans = cand
    return ans


def prune_by_weight(pairs, cap):
    # At most cap//w items of weight w can ever be taken; keep the
    # most valuable ones.  Turns 20,000 items at cap 60 into ~280.
    groups = {}
    for w, v in pairs:
        groups.setdefault(w, []).append(v)
    kept = []
    for w, vs in groups.items():
        room = cap // w
        if len(vs) > room:
            vs.sort(reverse=True)
            del vs[room:]
        kept.extend((w, v) for v in vs)
    return kept


def solve_case(ws, vs, cap):
    if not ws or cap == 0:
        return 0
    if max(ws) <= cap:
        if sum(ws) <= cap:
            return sum(vs)
        pairs = [(w, v) for w, v in zip(ws, vs) if v]
    else:
        pairs = [(w, v) for w, v in zip(ws, vs) if w <= cap and v]
        if not pairs:
            return 0
        pws, pvs = zip(*pairs)
        if sum(pws) <= cap:
            return sum(pvs)
    n = len(pairs)
    if n == 1:
        return pairs[0][1]
    total_v = sum(v for _, v in pairs)
    cap_cost = n * (cap + 1) if cap <= 4_000_000 else INF
    val_cost = n * (total_v + 1) if total_v <= 4_000_000 else INF
    mitm_cost = (1 << (n // 2 + 1)) * 6 if n <= 40 else INF
    if cap_cost <= val_cost and cap_cost <= mitm_cost:
        if n > 400 and cap <= 20_000:
            pairs = prune_by_weight(pairs, cap)
        return capacity_dp(pairs, cap)
    if val_cost <= mitm_cost:
        return value_dp(pairs, cap, total_v)
    return meet_middle(pairs, cap)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    if not nums:
        answers = []
    else:
        answers = []
        pos = 1
        for _ in range(nums[0]):
            count, cap = nums[pos], nums[pos + 1]
            seg = nums[pos + 2:pos + 2 + 2 * count]
            pos += 2 + 2 * count
            answers.append(str(solve_case(seg[0::2], seg[1::2], cap)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers))
        if answers:
            fh.write("\n")


if __name__ == "__main__":
    main()
