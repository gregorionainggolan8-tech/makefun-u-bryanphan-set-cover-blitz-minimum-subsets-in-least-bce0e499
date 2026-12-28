import math
import os
import random
import sys

sys.setrecursionlimit(10000)


def solve_one(U, sets):
    full = (1 << U) - 1
    union = 0
    for s in sets:
        union |= s
    if union != full:
        return -1
    # Dedupe, drop empty, drop dominated subsets (a subset of another
    # subset is never needed in a minimum cover).
    sets = list({s for s in sets if s})
    sets.sort(key=lambda s: -s.bit_count())
    kept = []
    for s in sets:
        for t in kept:
            if s | t == t:
                break
        else:
            kept.append(s)
    sets = kept
    if full in sets:
        return 1

    deg = [0] * U
    for s in sets:
        m = s
        while m:
            b = m & -m
            deg[b.bit_length() - 1] += 1
            m ^= b
    # Relabel elements by increasing degree: the lowest uncovered bit is
    # then always a least-covered element, which makes both the packing
    # bound and the branching choice cheap (no scan per search node).
    order = sorted(range(U), key=lambda e: deg[e])
    pos = [0] * U
    for i, e in enumerate(order):
        pos[e] = i
    nsets = []
    set_elems = []
    for s in sets:
        ns = 0
        es = []
        m = s
        while m:
            b = m & -m
            ne = pos[b.bit_length() - 1]
            ns |= 1 << ne
            es.append(ne)
            m ^= b
        nsets.append(ns)
        set_elems.append(es)
    sets = nsets
    ndeg = [deg[order[i]] for i in range(U)]

    elem_sets = [[] for _ in range(U)]  # element -> indices of subsets
    for j, es in enumerate(set_elems):
        for e in es:
            elem_sets[e].append(j)
    w = [1.0 / ndeg[e] if ndeg[e] else 0.0 for e in range(U)]
    val = [sum(w[e] for e in es) for es in set_elems]
    # Candidates for branching on an element, best value first.
    elem_masks = []
    for e in range(U):
        idx = sorted(elem_sets[e], key=lambda j: -val[j])
        elem_masks.append([sets[j] for j in idx])
    # conflict[e]: every element sharing a subset with e (packing bound).
    conflict = [0] * U
    for e in range(U):
        c = 0
        for s in elem_masks[e]:
            c |= s
        conflict[e] = c
    sizes = sorted((s.bit_count() for s in sets), reverse=True)
    pref = [0]
    for z in sizes:
        pref.append(pref[-1] + z)
    maxsz = sizes[0]

    # Lower bounds.
    lb = -(-U // maxsz)
    cnt = 0
    u = full
    while u:
        b = u & -u
        cnt += 1
        u &= ~conflict[b.bit_length() - 1]
    if cnt > lb:
        lb = cnt
    k = 0
    while pref[k] < U:
        k += 1
    if k > lb:
        lb = k
    ws = 0.0
    for e in range(U):
        if elem_masks[e]:
            ws += 1.0 / max(s.bit_count() for s in elem_masks[e])
    lb = max(lb, math.ceil(ws - 1e-9))

    # Upper bound: value greedy (score of a subset = sum of 1/degree over
    # its still-uncovered elements, maintained incrementally), then a few
    # deterministic noisy restarts.
    def greedy(rng, noise):
        scores = val[:]
        unc = full
        chosen = []
        while unc:
            if noise:
                bj = -1
                bs = -1.0
                for j, sc in enumerate(scores):
                    if sc > 0:
                        v = sc * (1.0 + noise * rng.random())
                        if v > bs:
                            bs = v
                            bj = j
            else:
                bj = scores.index(max(scores))
            chosen.append(bj)
            new = sets[bj] & unc
            unc &= ~sets[bj]
            scores[bj] = 0.0
            m = new
            while m:
                b = m & -m
                e = b.bit_length() - 1
                m ^= b
                we = w[e]
                for j in elem_sets[e]:
                    scores[j] -= we
        return chosen

    best = greedy(None, 0.0)
    ub = len(best)
    if ub > lb:
        seed = U * 1000003 + len(sets)
        for s in sets:
            seed = (seed * 1000003 + (s & 0xFFFFFFFF)) & 0xFFFFFFFFFFFF
        rng = random.Random(seed)
        for _ in range(8):
            c = greedy(rng, 0.5)
            if len(c) < ub:
                best = c
                ub = len(c)
                if ub <= lb:
                    break
    if ub > lb:
        # Local improvement of the best greedy cover: drop redundant
        # subsets, then repeatedly replace two subsets by a single one
        # covering everything only they covered.
        cover = [sets[j] for j in best]
        changed = True
        while changed and len(cover) > lb:
            changed = False
            for i in range(len(cover)):
                rest = 0
                for j, s in enumerate(cover):
                    if j != i:
                        rest |= s
                if rest == full:
                    cover.pop(i)
                    changed = True
                    break
            if changed:
                continue
            for i in range(len(cover)):
                for j in range(i + 1, len(cover)):
                    rest = 0
                    for t, s in enumerate(cover):
                        if t != i and t != j:
                            rest |= s
                    need = full & ~rest
                    e = (need & -need).bit_length() - 1
                    for s in elem_masks[e]:
                        if s & need == need:
                            cover = [cover[t] for t in range(len(cover))
                                     if t != i and t != j] + [s]
                            changed = True
                            break
                    if changed:
                        break
                if changed:
                    break
        ub = len(cover)
    if ub <= lb:
        return ub

    # Exact decision search: is there a cover with rem subsets?
    # Branch on the lowest uncovered element (least degree after
    # relabelling); prune by the largest-subsets bound and a greedy
    # packing bound; memoise failed uncovered masks.
    failed = {}

    def dfs(unc, rem):
        if not unc:
            return True
        if rem == 0:
            return False
        if failed.get(unc, -1) >= rem:
            return False
        if unc.bit_count() > pref[rem]:
            failed[unc] = rem
            return False
        cnt = 0
        u = unc
        while u:
            b = u & -u
            cnt += 1
            if cnt > rem:
                failed[unc] = rem
                return False
            u &= ~conflict[b.bit_length() - 1]
        e = (unc & -unc).bit_length() - 1
        if rem == 1:
            for s in elem_masks[e]:
                if s & unc == unc:
                    return True
            failed[unc] = rem
            return False
        for s in elem_masks[e]:
            if dfs(unc & ~s, rem - 1):
                return True
        if failed.get(unc, -1) < rem:
            failed[unc] = rem
        return False

    while ub > lb:
        if dfs(full, ub - 1):
            ub -= 1
        else:
            break
    return ub


def main():
    names = os.listdir("/input")
    name = names[0]
    with open(os.path.join("/input", name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    i = 0
    t = nums[i]
    i += 1
    out = []
    for _ in range(t):
        U = nums[i]
        M = nums[i + 1]
        i += 2
        sets = []
        for _ in range(M):
            k = nums[i]
            i += 1
            s = 0
            for _ in range(k):
                s |= 1 << nums[i]
                i += 1
            sets.append(s)
        out.append(str(solve_one(U, sets)))
    os.makedirs("/output", exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join("/output", out_name), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
