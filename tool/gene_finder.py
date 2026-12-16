#!/usr/bin/env python3
"""GeneSieve: self-training gene finder for prokaryotic and phage genomes."""
import os
import sys
import heapq
import numpy as np

BASE = np.full(256, 4, np.uint8)
for _c, _i in ((65, 0), (67, 1), (71, 2), (84, 3)):
    BASE[_c] = _i
    BASE[_c + 32] = _i
COMP = np.array([3, 2, 1, 0, 4], np.uint8)

STOPS_CFG = {0: (48, 50, 56), 1: (48, 50), 2: (48, 56), 3: (48,)}
STARTS = (14, 46, 62)
ATG, GTG, TTG = 14, 46, 62

P = {
    "min_codons": 30,
    "train_min_codons": 100,
    "alpha_pair": 300.0,
    "beta_codon": 60.0,
    "gamma_pos": 40.0,
    "lambda_glob": 300.0,
    "bg_pseudo": 20.0,
    "tau0": 4.0,
    "tau1": 0.10,
    "gene_cost": 6.0,
    "comp_lambda": 0.6,
    "max_overlap": 50,
    "cand_slack": 12.0,
    "rbs_weight": 0.5,
    "n_refine": 2,
    "detect_margin": 40.0,
    "detect_rel_margin": 0.0005,
}


def _env_params():
    raw = os.environ.get("GENE_PARAMS")
    if not raw:
        return
    for kv in raw.split(","):
        k, v = kv.split("=")
        P[k.strip()] = float(v)


_env_params()

START_PRIOR = np.zeros(64)
START_PRIOR[GTG] = -1.0
START_PRIOR[TTG] = -1.4
RBS_D = tuple(range(3, 14))


def dbg(msg):
    if os.environ.get("GENE_DEBUG"):
        sys.stderr.write("[genesieve] %s\n" % msg)


def read_fasta(path):
    data = open(path, "rb").read()
    names, seqs = [], []
    for part in data.split(b">")[1:]:
        nl = part.find(b"\n")
        if nl < 0:
            nl = len(part)
        head = part[:nl].split()
        name = head[0].decode("utf-8", "replace") if head else "contig"
        s = part[nl + 1:].translate(None, b" \t\r\n0123456789*-~").upper()
        if s:
            names.append(name)
            seqs.append(np.frombuffer(s, dtype=np.uint8))
    return names, seqs


def encode_arr(raw):
    return BASE[raw]


def revcomp(c):
    return COMP[c[::-1]]


def frame_codons(c, f):
    L = len(c)
    n = (L - f) // 3
    if n <= 0:
        return None
    b1 = c[f: f + 3 * n: 3].astype(np.int32)
    b2 = c[f + 1: f + 3 * n: 3].astype(np.int32)
    b3 = c[f + 2: f + 3 * n: 3].astype(np.int32)
    cod = (b1 << 4) | (b2 << 2) | b3
    valid = (b1 < 4) & (b2 < 4) & (b3 < 4)
    return cod, valid, n


class Tables:
    __slots__ = ("pair", "marg", "stop")


def dinuc_counts(codes_list):
    n16 = np.zeros(16, np.float64)
    for c in codes_list:
        a = c.astype(np.int64)
        m = (a[:-1] < 4) & (a[1:] < 4)
        idx = (a[:-1][m] << 2) | a[1:][m]
        n16 += np.bincount(idx, minlength=16)
    return n16


def bg_table(n16, pseudo):
    tot = n16.sum()
    row = n16.reshape(4, 4)
    q1 = (row.sum(1) + pseudo) / (tot + 4 * pseudo)
    q2 = (row + pseudo) / (row.sum(1, keepdims=True) + 4 * pseudo)
    b1 = np.arange(64) >> 4
    b2 = (np.arange(64) >> 2) & 3
    b3 = np.arange(64) & 3
    pbg = q1[b1] * q2[b1, b2] * q2[b2, b3]
    return np.log(np.maximum(pbg, 1e-12)), q1


def add_spans(acc, cod, valid, spans):
    n_pair, n_cod, n_pos, n_stop = acc
    codv = np.where(valid, cod, 0)
    for a, e in spans:
        seg = codv[a: e + 1]
        segv = valid[a: e + 1]
        if len(seg) > 1:
            idx = (seg[:-1].astype(np.int64) << 6) | seg[1:]
            m = segv[:-1] & segv[1:]
            n_pair += np.bincount(idx[m], minlength=4096)
        s = seg[segv]
        n_cod += np.bincount(s, minlength=64)
        for k in range(3):
            n_pos[k] += np.bincount((s >> (4 - 2 * k)) & 3, minlength=4)
        n_stop[cod[e]] += 1.0
    return acc


def build_tables(counts, bg_log, q1, glob=None):
    n_pair, n_cod, n_pos, n_stop = counts
    c1 = np.arange(64) >> 4
    c2 = (np.arange(64) >> 2) & 3
    c3 = np.arange(64) & 3
    ppos = (n_pos + P["gamma_pos"] * q1[None, :]) / (
        n_pos.sum(1, keepdims=True) + P["gamma_pos"])
    ppos_cod = ppos[0][c1] * ppos[1][c2] * ppos[2][c3]
    pcode = (n_cod + P["beta_codon"] * ppos_cod) / (n_cod.sum() + P["beta_codon"])
    if glob is None:
        row = n_pair.reshape(64, 64)
        pcond = (row + P["alpha_pair"] * pcode[None, :]) / (
            row.sum(1, keepdims=True) + P["alpha_pair"])
    else:
        g_pair, g_cod, g_pos, g_stop = glob
        gppos = (g_pos + P["gamma_pos"] * q1[None, :]) / (
            g_pos.sum(1, keepdims=True) + P["gamma_pos"])
        gppos_cod = gppos[0][c1] * gppos[1][c2] * gppos[2][c3]
        gpcode = (g_cod + P["beta_codon"] * gppos_cod) / (
            g_cod.sum() + P["beta_codon"])
        grow = g_pair.reshape(64, 64)
        gpcond = (grow + P["alpha_pair"] * gpcode[None, :]) / (
            grow.sum(1, keepdims=True) + P["alpha_pair"])
        row = n_pair.reshape(64, 64)
        lam = P["lambda_glob"]
        pcond = (row + lam * gpcond) / (row.sum(1, keepdims=True) + lam)
    pcond = np.maximum(pcond, 1e-12)
    t = Tables()
    t.pair = (np.log(pcond) - bg_log[None, :]).reshape(-1)
    t.marg = np.log(np.maximum(pcode, 1e-12)) - bg_log
    ns = n_stop + 1.0
    t.stop = np.log((ns / ns.sum()) / (1.0 / 3.0))
    return t


def train_pwm(windows, bg4, iters=2):
    consensus = np.array([0, 2, 2, 0, 2, 2])
    logodds = np.where(np.arange(6)[:, None] == consensus[None, :], 1.5, -0.8)
    logodds = np.hstack([logodds, np.zeros((6, 1))])
    prior_d = np.array([0.06, 0.09, 0.12, 0.15, 0.15, 0.12, 0.09, 0.07, 0.06,
                        0.05, 0.04])
    spacer = np.log(prior_d / prior_d.mean())
    windows = np.asarray(windows, dtype=np.int32)
    for _ in range(iters):
        nd = len(RBS_D)
        m = len(windows)
        bscore = np.full(m, -1e18)
        best = np.zeros(m, np.int64)
        for di, d in enumerate(RBS_D):
            col = 20 - d - 6
            sc = np.zeros(m)
            for p in range(6):
                sc += logodds[p][windows[:, col + p]]
            sc += spacer[di]
            upd = sc > bscore
            bscore[upd] = sc[upd]
            best[upd] = di
        counts_p = np.zeros((6, 4))
        counts_d = np.zeros(nd)
        tot = 0
        for i in range(m):
            col = 20 - RBS_D[best[i]] - 6
            ok = True
            for p in range(6):
                b = windows[i, col + p]
                if b > 3:
                    ok = False
                    break
                counts_p[p, b] += 1
            if ok:
                counts_d[best[i]] += 1
                tot += 1
        if tot < 10:
            break
        pb = np.maximum(counts_p + 0.3, 1e-9) / bg4[None, :]
        med = np.maximum(np.median(pb, axis=1, keepdims=True), 1e-9)
        logodds = np.hstack([np.log(pb / med), np.zeros((6, 1))])
        spacer = np.log((counts_d + 1.0) / (counts_d.sum() + nd))
    return logodds, spacer


def rbs_scores(windows, pwm, spacer):
    windows = np.asarray(windows, dtype=np.int32)
    best = None
    for di, d in enumerate(RBS_D):
        col = 20 - d - 6
        sc = np.zeros(len(windows))
        for p in range(6):
            sc += pwm[p][windows[:, col + p]]
        sc += spacer[di]
        best = sc if best is None else np.maximum(best, sc)
    return best


def orf_spans(stops, rlen_min):
    if len(stops) == 0:
        return None
    rstart = np.empty(len(stops), np.int64)
    rstart[0] = 0
    if len(stops) > 1:
        rstart[1:] = stops[:-1] + 1
    rend = stops
    keep = (rend - rstart + 1) >= rlen_min
    return rstart, rend, keep


def frame_cum(fr, tables):
    cod, valid, n = fr["cod"], fr["valid"], fr["n"]
    codv = fr["codv"]
    lp = np.empty(n)
    if n > 1:
        pi = (codv[:-1].astype(np.int64) << 6) | codv[1:]
        lp[1:] = tables.pair[pi]
    lp[0] = tables.marg[codv[0]]
    lp[~valid] = 0.0
    cum = np.empty(n + 1)
    cum[0] = 0.0
    np.cumsum(lp, out=cum[1:])
    return cum


def comp_range(S, E0, strand_f, f, L):
    if strand_f == 0:
        s1, e1 = S, E0
    else:
        s1, e1 = L - 1 - E0, L - 1 - S
    k1 = -((f - s1) // 3)
    k2 = (e1 - 2 - f) // 3
    return k1, k2


def predict_contig(codes, L, tables6, stop_tab, start_tab, pwm, spacer):
    frames = []
    for strand in (0, 1):
        c = codes if strand == 0 else revcomp(codes)
        for f in range(3):
            fr = frame_codons(c, f)
            if fr is None:
                frames.append(None)
                continue
            cod, valid, n = fr
            frames.append({
                "strand": strand, "f": f, "cod": cod, "valid": valid,
                "codv": np.where(valid, cod, 0), "n": n, "c": c,
            })
    alive = [i for i, fr in enumerate(frames) if fr is not None]
    for i in alive:
        frames[i]["cum"] = frame_cum(frames[i], tables6[i])
    cand_a, cand_e, cand_w, cand_r, cand_fk = [], [], [], [], []
    cand_S, cand_E0 = [], []
    run_offset = 0
    for fi in alive:
        fr = frames[fi]
        cod, valid, codv, cum, n = fr["cod"], fr["valid"], fr["codv"], fr["cum"], fr["n"]
        strand, f, c = fr["strand"], fr["f"], fr["c"]
        stops = np.flatnonzero(valid & stop_tab[codv])
        starts = np.flatnonzero(valid & start_tab[codv])
        sp = orf_spans(stops, P["min_codons"])
        if sp is None:
            continue
        rstart, rend, keep = sp
        if not keep.any():
            continue
        run_of_start = np.searchsorted(stops, starts, "left")
        ins = run_of_start < len(stops)
        starts = starts[ins]
        run_of_start = run_of_start[ins]
        smask = keep[run_of_start]
        bmask = keep & (rstart == 0)
        a_arr = np.concatenate([starts[smask], rstart[bmask]])
        e_arr = np.concatenate([stops[run_of_start[smask]], rend[bmask]])
        r_arr = np.concatenate([run_of_start[smask], np.flatnonzero(bmask)])
        b_arr = np.concatenate([np.zeros(int(smask.sum()), bool),
                                np.ones(int(bmask.sum()), bool)])
        if len(a_arr) == 0:
            continue
        llr = cum[e_arr + 1] - cum[a_arr]
        lc = (e_arr - a_arr + 1).astype(np.float64)
        if strand == 0:
            S = f + 3 * a_arr
            E0 = f + 3 * e_arr + 2
        else:
            S = L - 3 * a_arr - 3
            E0 = L - 3 * e_arr - 1
        comp = np.zeros(len(a_arr))
        for fj in alive:
            if fj == fi:
                continue
            frj = frames[fj]
            k1, k2 = comp_range(S, E0, frj["strand"], frj["f"], L)
            ok = k2 >= k1
            k1c = np.clip(k1, 0, max(0, frj["n"]))
            k2c = np.clip(k2 + 1, 0, frj["n"])
            d = frj["cum"][k2c] - frj["cum"][k1c]
            comp = np.maximum(comp, np.where(ok, d, 0.0))
        if pwm is not None:
            a3 = f + 3 * a_arr
            win_ok = a3 >= 20
            idx = np.clip(a3[:, None] + np.arange(-20, 0), 0, L - 1).astype(np.int64)
            U = c[idx]
            U[~win_ok] = 0
            rb = rbs_scores(U, pwm, spacer) * P["rbs_weight"]
            rb[~win_ok] = 0.0
        else:
            rb = np.zeros(len(a_arr))
        prior = np.where(b_arr, 0.0, START_PRIOR[codv[a_arr]])
        w = llr - P["comp_lambda"] * comp + rb + prior + tables6[fi].stop[cod[e_arr]]
        w = w - P["gene_cost"]
        good = w >= P["tau0"] + P["tau1"] * lc
        if not good.any():
            continue
        cand_a.append(a_arr[good])
        cand_e.append(e_arr[good])
        cand_w.append(w[good])
        cand_r.append(r_arr[good] + run_offset)
        cand_fk.append(np.full(int(good.sum()), fi, np.int64))
        cand_S.append(S[good])
        cand_E0.append(E0[good])
        run_offset += len(stops)
    if not cand_a:
        return []
    A = np.concatenate(cand_a)
    E = np.concatenate(cand_e)
    W = np.concatenate(cand_w)
    R = np.concatenate(cand_r)
    FK = np.concatenate(cand_fk)
    S = np.concatenate(cand_S)
    E0 = np.concatenate(cand_E0)
    order = np.argsort(R, kind="stable")
    A, E, W, R, FK, S, E0 = A[order], E[order], W[order], R[order], FK[order], S[order], E0[order]
    bounds = np.flatnonzero(np.diff(R)) + 1
    starts_at = np.concatenate(([0], bounds))
    sizes = np.concatenate((bounds, [len(R)])) - starts_at
    run_max = np.maximum.reduceat(W, starts_at)
    keepc = W >= np.repeat(run_max, sizes) - P["cand_slack"]
    A, E, W, R, FK, S, E0 = (A[keepc], E[keepc], W[keepc], R[keepc], FK[keepc],
                             S[keepc], E0[keepc])
    order = np.argsort(S, kind="stable")
    A, E, W, R, FK, S, E0 = A[order], E[order], W[order], R[order], FK[order], S[order], E0[order]
    n_c = len(S)
    lastpos = np.zeros(R.max() + 1, np.int64)
    np.maximum.at(lastpos, R, np.arange(n_c))
    is_last = lastpos[R] == np.arange(n_c)
    heap = []
    runmax = 0.0
    src_run = -1
    buf_val = {}
    buf_cand = {}
    buf_src = {}
    for i in range(n_c):
        lim = S[i] + P["max_overlap"]
        while heap and heap[0][0] <= lim:
            ev, ev_val, ev_run = heapq.heappop(heap)
            if ev_val > runmax:
                runmax = ev_val
                src_run = ev_run
        v = W[i] + runmax
        r = R[i]
        if r not in buf_val or v > buf_val[r]:
            buf_val[r] = v
            buf_cand[r] = i
            buf_src[r] = src_run
        if is_last[i]:
            heapq.heappush(heap, (E0[i], buf_val[r], r))
    if not buf_val:
        return []
    r = max(buf_val, key=buf_val.get)
    chosen = []
    seen = set()
    while r >= 0 and r in buf_cand and r not in seen:
        seen.add(r)
        i = buf_cand[r]
        chosen.append(i)
        r = buf_src[R[i]]
    genes = []
    for i in chosen:
        fi = FK[i]
        fr = frames[fi]
        genes.append((fr["strand"], fr["f"], int(A[i]), int(E[i]), float(W[i])))
    return genes


def gene_coords(strand, f, a, e, L):
    if strand == 0:
        return 3 * a + 1, 3 * e + 3
    return L - 3 * e - 2, L - 3 * a


def initial_counts(contigs, assign, nclu, stop_tab):
    clu = []
    for j in range(nclu):
        codes_j = [c for i, (oi, c, L) in enumerate(contigs) if assign[i] == j]
        n16 = dinuc_counts(codes_j)
        bg_log, q1 = bg_table(n16, P["bg_pseudo"])
        acc = [np.zeros(4096), np.zeros(64), np.zeros((3, 4)), np.zeros(64)]
        for c in codes_j:
            for strand in (0, 1):
                cc = c if strand == 0 else revcomp(c)
                for f in range(3):
                    fr = frame_codons(cc, f)
                    if fr is None:
                        continue
                    cod, valid, n = fr
                    codv = np.where(valid, cod, 0)
                    stops = np.flatnonzero(valid & stop_tab[codv])
                    sp = orf_spans(stops, P["train_min_codons"])
                    if sp is None:
                        continue
                    rstart, rend, keep = sp
                    if not keep.any():
                        continue
                    add_spans(acc, cod, valid, zip(rstart[keep], rend[keep]))
        clu.append((acc, bg_log, q1))
    return clu


def sum_counts(counts_list):
    return [sum(x[k] for x in counts_list) for k in range(4)]


def predict(names, seqs):
    all_c = [encode_arr(s) for s in seqs]
    contigs = [(i, all_c[i], len(all_c[i])) for i in range(len(all_c))
               if len(all_c[i]) >= 3 * P["min_codons"]]
    if not contigs:
        return {}, 0
    cfg_list = (0, 1, 2, 3)
    assign, cents = cluster_by_gc([(c, L) for _, c, L in contigs])
    nclu = len(cents)
    dbg("clusters=%d cfg_candidates=%s" % (nclu, cents))
    stop_tabs = {}
    for cfg in cfg_list:
        st = np.zeros(64, bool)
        st[list(STOPS_CFG[cfg])] = True
        stop_tabs[cfg] = st
    start_tab = np.zeros(64, bool)
    start_tab[list(STARTS)] = True

    best_cfg, best_total, best_state = 0, -1e18, None
    for cfg in cfg_list:
        st = stop_tabs[cfg]
        clu = initial_counts(contigs, assign, nclu, st)
        glob = sum_counts([x[0] for x in clu])
        tables = [build_tables(clu[j][0], clu[j][1], clu[j][2], glob=glob)
                  for j in range(nclu)]
        tables6_per_clu = None
        total = 0.0
        ngenes = 0
        for idx, (oi, c, L) in enumerate(contigs):
            j = assign[idx]
            t6 = [tables[j]] * 6
            gl = predict_contig(c, L, t6, st, start_tab, None, None)
            total += sum(g[4] for g in gl)
            ngenes += len(gl)
        dbg("cfg=%d total=%.1f genes=%d" % (cfg, total, ngenes))
        if cfg == 0:
            best_total = total
            best_cfg = 0
        elif total > best_total + P["detect_margin"] + P["detect_rel_margin"] * abs(best_total):
            best_total = total
            best_cfg = cfg
    dbg("chosen cfg=%d" % best_cfg)
    st = stop_tabs[best_cfg]
    clu = initial_counts(contigs, assign, nclu, st)
    base_counts = [x[0] for x in clu]
    bg_logs = [x[1] for x in clu]
    q1s = [x[2] for x in clu]
    glob = sum_counts(base_counts)
    tables = [build_tables(base_counts[j], bg_logs[j], q1s[j], glob=glob)
              for j in range(nclu)]
    pwm, spacer = None, None
    all_genes = {}
    for rnd in range(P["n_refine"] + 1):
        all_genes = {}
        pwm_wins = []
        gene_counts = [[np.zeros(4096), np.zeros(64), np.zeros((3, 4)), np.zeros(64)]
                       for _ in range(nclu)]
        for idx, (oi, c, L) in enumerate(contigs):
            j = assign[idx]
            t6 = [tables[j]] * 6
            gl = predict_contig(c, L, t6, st, start_tab, pwm, spacer)
            out = []
            for (strand, f, a, e, w) in gl:
                left, right = gene_coords(strand, f, a, e, L)
                out.append((left, right, strand, w))
                if rnd < P["n_refine"]:
                    cc = c if strand == 0 else revcomp(c)
                    fr = frame_codons(cc, f)
                    add_spans(gene_counts[j], fr[0], fr[1], [(a, e)])
                    a3 = f + 3 * a
                    if a3 >= 20:
                        win = cc[a3 - 20:a3]
                        if len(win) == 20:
                            pwm_wins.append(win)
            all_genes[oi] = out
        dbg("round=%d genes=%d" % (rnd, sum(len(v) for v in all_genes.values())))
        if rnd < P["n_refine"]:
            eff_counts = []
            for j in range(nclu):
                if gene_counts[j][1].sum() >= 1500:
                    eff_counts.append(gene_counts[j])
                else:
                    eff_counts.append(base_counts[j])
            glob = sum_counts(eff_counts)
            tables = [build_tables(eff_counts[j], bg_logs[j], q1s[j], glob=glob)
                      for j in range(nclu)]
            if len(pwm_wins) >= 30:
                allb = np.concatenate([c for _, c, L in contigs])
                v = allb[allb < 4]
                bg4 = np.array([(v == b).mean() for b in range(4)]) + 1e-3
                pwm, spacer = train_pwm(pwm_wins, bg4)
    return all_genes, best_cfg


def cluster_by_gc(contigs, max_k=8):
    gcs = []
    for c, _L in contigs:
        v = c[c < 4]
        gcs.append(((v == 1).sum() + (v == 2).sum()) / max(1, len(v)))
    n = len(contigs)
    if n <= 2 or max(gcs) - min(gcs) < 0.025:
        return [0] * n, [float(np.mean(gcs))]
    k = min(max_k, n)
    cents = np.quantile(gcs, [(i + 0.5) / k for i in range(k)])
    assign = [0] * n
    for _ in range(20):
        assign = [int(np.argmin(np.abs(cents - g))) for g in gcs]
        newc = []
        for j in range(k):
            members = [gcs[i] for i in range(n) if assign[i] == j]
            newc.append(float(np.mean(members)) if members else float(cents[j]))
        if np.allclose(newc, cents, atol=1e-4):
            cents = newc
            break
        cents = newc
    used = sorted(set(assign))
    remap = {j: i for i, j in enumerate(used)}
    assign = [remap[a] for a in assign]
    cents = [cents[j] for j in used]
    return assign, cents


def fallback(names, seqs):
    out = {}
    stop_tab = np.zeros(64, bool)
    stop_tab[list(STOPS_CFG[0])] = True
    for i, s in enumerate(seqs):
        c = encode_arr(s)
        L = len(c)
        best = None
        for strand in (0, 1):
            cc = c if strand == 0 else revcomp(c)
            for f in range(3):
                fr = frame_codons(cc, f)
                if fr is None:
                    continue
                cod, valid, n = fr
                codv = np.where(valid, cod, 0)
                stops = np.flatnonzero(valid & stop_tab[codv])
                sp = orf_spans(stops, 100)
                if sp is None:
                    continue
                rstart, rend, keep = sp
                if not keep.any():
                    continue
                ln = (rend - rstart + 1)[keep]
                k = int(np.argmax(ln))
                if best is None or ln[k] > best[0]:
                    best = (ln[k], strand, f, int(rstart[keep][k]), int(rend[keep][k]))
        if best is not None:
            _, strand, f, a, e = best
            left, right = gene_coords(strand, f, a, e, L)
            out[i] = [(left, right, strand, 0.0)]
    return out


def write_gff(path, names, all_genes):
    lines = ["##gff-version 3"]
    n = 0
    for i, name in enumerate(names):
        for (left, right, strand, w) in sorted(all_genes.get(i, [])):
            n += 1
            lines.append(
                "%s\tGeneSieve\tCDS\t%d\t%d\t%.1f\t%s\t0\tID=g%d" %
                (name, left, right, max(w, 0.0), "+" if strand == 0 else "-", n))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    genome_path, out_path = sys.argv[1], sys.argv[2]
    names, seqs = read_fasta(genome_path)
    try:
        all_genes, cfg = predict(names, seqs)
        if not any(all_genes.values()):
            all_genes = fallback(names, seqs)
    except Exception:
        import traceback
        traceback.print_exc()
        all_genes = fallback(names, seqs)
    write_gff(out_path, names, all_genes)


if __name__ == "__main__":
    main()
