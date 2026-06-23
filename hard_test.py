"""
V3 pipeline ni QIYIN so'rovlar bilan ishga tushirish
=====================================================
python run_hard_test.py --pdf-dir ./pdfs

Bu skript pipeline_v3.py va hard_queries.py ni import qiladi.
Ikkala faylni bir papkada saqlang.
"""

import os, json, argparse
import numpy as np
from scipy import stats
from collections import defaultdict

# Pipeline komponentlari
from local_pipeline import (
    load_pdfs, chunk_all, extract_terms, 
    compute_ppmi, compute_morph, build_graph,
    sa_expand, BM25, Dense, rrf, ndcg, mrr, mapk
)
from hard_queries import hard_queries, HARD_QUERIES


def evaluate_hard(bm25, dense, G, queries, output_dir):
    """8 model solishtirish — qiyin so'rovlar bilan"""
    
    print("\n" + "="*60)
    print("NATIJALAR — QIYIN SO'ROVLAR (%d ta)" % len(queries))
    print("="*60)
    
    # Modellar
    def run_model(name, func):
        scores = []
        for q, qt, rel, intent in queries:
            r = func(q, qt, rel)
            scores.append({
                "ndcg": ndcg(r, rel),
                "mrr": mrr(r, rel),
                "map": mapk(r, rel),
                "intent": intent,
                "query": q
            })
        return name, scores
    
    models = []
    
    # 1. BM25
    models.append(run_model("BM25", 
        lambda q,qt,rel: bm25.search(qt, None, 0)))
    
    # 2. BM25+QE
    models.append(run_model("BM25+QE", 
        lambda q,qt,rel: bm25.search(qt, sa_expand(G, qt), 0.3)))
    
    # 3. Dense
    if dense and dense.model:
        models.append(run_model("Dense", 
            lambda q,qt,rel: dense.search(q)))
    
    # 4. RRF(BM25+Dense)
    if dense and dense.model:
        models.append(run_model("RRF(BM25+Dense)", 
            lambda q,qt,rel: rrf([bm25.search(qt,None,0,20), dense.search(q,20)])))
    
    # 5. RRF(BM25+QE+Dense) — asosiy
    if dense and dense.model:
        def rrf_bqd(q,qt,rel):
            exp = sa_expand(G, qt)
            return rrf([bm25.search(qt, exp, 0.3, 20), dense.search(q, 20)])
        models.append(run_model("RRF(BM25+QE+Dense)", rrf_bqd))
    
    # 6. Dense+QE
    if dense and dense.model:
        def dqe(q,qt,rel):
            exp = sa_expand(G, qt, max_k=3)
            return dense.search(q + " " + " ".join(exp.keys()))
        models.append(run_model("Dense+QE", dqe))
    
    # 7. RRF(3-way)
    if dense and dense.model:
        def rrf3(q,qt,rel):
            exp = sa_expand(G, qt)
            return rrf([bm25.search(qt,None,0,20), bm25.search(qt,exp,0.3,20), dense.search(q,20)])
        models.append(run_model("RRF(3-way)", rrf3))
    
    # === UMUMIY JADVAL ===
    print("\n  %-25s %9s %9s %9s" % ("Model", "nDCG@10", "MRR", "MAP"))
    print("  " + "-"*55)
    
    results = {}
    for name, scores in models:
        an = np.mean([s["ndcg"] for s in scores])
        am = np.mean([s["mrr"] for s in scores])
        aa = np.mean([s["map"] for s in scores])
        sn = np.std([s["ndcg"] for s in scores])
        results[name] = {"nDCG@10": round(an,4), "std": round(sn,4), 
                         "MRR": round(am,4), "MAP": round(aa,4)}
        print("  %-25s %8.4f  %8.4f  %8.4f" % (name, an, am, aa))
    
    # Best vs BM25 t-test
    bm25_scores = [s["ndcg"] for s in models[0][1]]
    best_model = max(models, key=lambda x: np.mean([s["ndcg"] for s in x[1]]))
    if best_model[0] != "BM25":
        best_scores = [s["ndcg"] for s in best_model[1]]
        t, p = stats.ttest_rel(best_scores, bm25_scores)
        print("\n  %s vs BM25: t=%.3f, p=%.4f" % (best_model[0], t, p))
    
    # === INTENT BO'YICHA ===
    print("\n  INTENT BO'YICHA TAHLIL:")
    print("  %-15s %6s %6s %6s %6s" % ("Intent", "n", "BM25", "QE", "Dense" if dense and dense.model else ""))
    print("  " + "-"*50)
    
    intents = sorted(set(s["intent"] for s in models[0][1]))
    for intent in intents:
        n = sum(1 for s in models[0][1] if s["intent"] == intent)
        bm25_avg = np.mean([s["ndcg"] for s in models[0][1] if s["intent"] == intent])
        qe_avg = np.mean([s["ndcg"] for s in models[1][1] if s["intent"] == intent])
        d_avg = 0
        if len(models) > 2:
            d_avg = np.mean([s["ndcg"] for s in models[2][1] if s["intent"] == intent])
        print("  %-15s %6d %6.3f %6.3f %6.3f" % (intent, n, bm25_avg, qe_avg, d_avg))
    
    # === HAR BIR SO'ROV ===
    print("\n  HAR BIR SO'ROV:")
    print("  %-35s %6s %6s %6s %6s  Expanded" % ("Query", "BM25", "QE", "Dense", "RRF3"))
    print("  " + "-"*95)
    
    for q, qt, rel, intent in queries:
        s1 = ndcg(bm25.search(qt, None, 0), rel)
        exp = sa_expand(G, qt)
        s2 = ndcg(bm25.search(qt, exp, 0.3), rel)
        s3 = 0; s4 = 0
        if dense and dense.model:
            dr = dense.search(q, 20)
            s3 = ndcg(dr, rel)
            s4 = ndcg(rrf([bm25.search(qt,None,0,20), bm25.search(qt,exp,0.3,20), dr]), rel)
        
        es = ", ".join("%s(%.2f)" % (t,a) for t,a in sorted(exp.items(), key=lambda x:-x[1])[:3])
        if not es: es = "--"
        
        # Marker
        best_s = max(s1, s2, s3, s4)
        if s2 == best_s and s2 > s1:
            marker = "QE+"
        elif s4 == best_s and s4 > s1:
            marker = "RRF+"
        elif s3 == best_s and s3 > s1:
            marker = "D+"
        else:
            marker = ""
        
        print("  [%s] %-28s %6.3f %6.3f %6.3f %6.3f  %s %s" % 
              (intent[:4], q[:28], s1, s2, s3, s4, marker, es))
    
    # === LAMBDA SENSITIVITY ===
    print("\n  LAMBDA SENSITIVITY:")
    for lam in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]:
        scores = []
        for q, qt, rel, _ in queries:
            if lam > 0:
                exp = sa_expand(G, qt)
            else:
                exp = None
            r = bm25.search(qt, exp, lam)
            scores.append(ndcg(r, rel))
        print("    lambda=%.2f -> nDCG@10=%.4f" % (lam, np.mean(scores)))
    
    # Saqlash
    with open(os.path.join(output_dir, "hard_results.json"), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-dir", default="./pdfs")
    parser.add_argument("--output", default="./results_hard")
    parser.add_argument("--no-dense", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    
    # Pipeline
    print("\n" + "="*60 + "\n1. PDF\n" + "="*60)
    ts = load_pdfs(args.pdf_dir)
    if not ts: return
    
    print("\n" + "="*60 + "\n2. Chunk\n" + "="*60)
    ch = chunk_all(ts)
    
    print("\n" + "="*60 + "\n3. Terminlar\n" + "="*60)
    terms = extract_terms(ch)
    
    print("\n" + "="*60 + "\n4. Signallar\n" + "="*60)
    ppmi = compute_ppmi(terms, ch)
    morph = compute_morph(terms)
    
    print("\n" + "="*60 + "\n5. Graf\n" + "="*60)
    G = build_graph(terms, ppmi, morph)
    print("  %d tugun, %d qirra" % (G.number_of_nodes(), G.number_of_edges()))
    
    bm25 = BM25(ch)
    
    dense = None
    if not args.no_dense:
        print("\n" + "="*60 + "\n6. Dense\n" + "="*60)
        dense = Dense(ch)
    
    print("\n" + "="*60 + "\n7. Qiyin so'rovlar\n" + "="*60)
    queries = create_hard_queries(ch)
    
    evaluate_hard(bm25, dense, G, queries, args.output)
    
    print("\n" + "="*60)
    print("TAYYOR! -> %s/" % args.output)
    print("="*60)


if __name__ == "__main__":
    main()