"""
UzLegalQA v3: Graf QE + XLM-RoBERTa Dense + RRF Gibrid
========================================================
python pipeline_v3.py --pdf-dir ./pdfs
python pipeline_v3.py --pdf-dir ./pdfs --no-dense
"""
import os,re,json,math,argparse
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats

STOP={'va','yoki','ham','esa','bilan','uchun','shu','bu','bir','har','boʻlgan','boʻlsa','kerak','mumkin','shart','tartibda','asosida','muvofiq','koʻra','binoan','hamda','qilinadi','etiladi','belgilanadi','oʻzbekiston','respublikasining','qonunchilik','qonunchilikda','nazarda','tutilgan','taqdirda','toʻgʻrisida','toʻgʻrisidagi','boʻyicha','holda','hollar','hollarda','modda','bob','qism','boʻlim','kiritilgan','koʻrsatilgan','belgilangan','oʻzgartirishlar'}

def load_pdfs(d):
    import pdfplumber
    nm={"fuqarolik":"Fuqarolik kodeksi","jinoyat":"Jinoyat kodeksi","mehnat":"Mehnat kodeksi","oila":"Oila kodeksi","soliq":"Soliq kodeksi","mamuriy":"Mamuriy javobgarlik kodeksi","yer":"Yer kodeksi","uyjoy":"Uy-joy kodeksi","uy-joy":"Uy-joy kodeksi","saylov":"Saylov kodeksi"}
    ts={}
    for f in sorted(x for x in os.listdir(d) if x.endswith('.pdf')):
        b=os.path.splitext(f)[0].lower()
        n=next((v for k,v in nm.items() if k in b),b)
        print("  %s..." % f, end=" ")
        pp=[]
        with pdfplumber.open(os.path.join(d,f)) as pdf:
            for p in pdf.pages:
                t=p.extract_text()
                if t: pp.append(t)
        txt="\n".join(pp)
        if len(txt)<100: print("XATO"); continue
        ts[b]={"name":n,"text":txt}
        print("OK - %d soz" % len(txt.split()))
    return ts

def chunk_all(ts):
    pat=r'(\d+[\d\-]*\s*-\s*modda[\.\s])'
    chs=[]
    for cid,info in ts.items():
        parts=re.split(pat,info["text"],flags=re.IGNORECASE)
        cc=[];i=0
        if parts and not re.match(pat,parts[0],re.IGNORECASE):
            h=re.sub(r'\s+',' ',parts[0]).strip()
            if len(h)>50: cc.append({"code":info["name"],"article":"sarlavha","text":h})
            i=1
        while i<len(parts)-1:
            mk=parts[i].strip(); bd=parts[i+1].strip() if i+1<len(parts) else ""
            fl=re.sub(r'\s+',' ',mk+" "+bd).strip()
            if len(fl)>20:
                nm2=re.match(r'(\d+[\d\-]*)',mk)
                cc.append({"code":info["name"],"article":("%s-modda" % nm2.group(1)) if nm2 else "?-modda","text":fl})
            i+=2
        chs.extend(cc); print("  %s: %d chunk" % (info["name"],len(cc)))
    print("  JAMI: %d" % len(chs)); return chs

def extract_terms(chunks,min_freq=3,max_t=800):
    N=len(chunks)
    uf,ud,bf,bd2=Counter(),Counter(),Counter(),Counter()
    for c in chunks:
        ws=[w for w in c["text"].lower().split() if len(w)>=3 and w not in STOP and re.match(r'^[\w\'-]+$',w,re.UNICODE)]
        wset=set(ws)
        for w in ws: uf[w]+=1
        for w in wset: ud[w]+=1
        bset=set()
        for i in range(len(ws)-1):
            bg=ws[i]+" "+ws[i+1]; bf[bg]+=1; bset.add(bg)
        for bg in bset: bd2[bg]+=1
    sc={}
    for w,tf in uf.items():
        if tf>=min_freq: sc[w]=tf*math.log(N/(ud[w]+1))
    for bg,tf in bf.items():
        if tf>=min_freq: sc[bg]=1.5*tf*math.log(N/(bd2[bg]+1))
    terms=[t for t,_ in sorted(sc.items(),key=lambda x:-x[1])[:max_t]]
    nb=sum(1 for t in terms if ' ' in t)
    print("  %d termin (%d bigram, %d unigram)" % (len(terms),nb,len(terms)-nb))
    print("  Top-15:", terms[:15])
    return terms

def compute_ppmi(terms,chunks):
    print("  PPMI...",end=" ")
    N=len(chunks); td=defaultdict(set)
    for i,c in enumerate(chunks):
        tl=c["text"].lower()
        for t in terms:
            if t in tl: td[t].add(i)
    mx={}
    for i in range(len(terms)):
        for j in range(i+1,len(terms)):
            t1,t2=terms[i],terms[j]; co=td[t1]&td[t2]
            if len(co)<2: continue
            pmi=math.log2((len(co)/N)/((len(td[t1])/N)*(len(td[t2])/N)))
            if pmi>0: mx[(t1,t2)]=pmi; mx[(t2,t1)]=pmi
    if mx:
        mv=max(mx.values()); mx={k:v/mv for k,v in mx.items()}
    print("%d" % (len(mx)//2)); return mx

def compute_morph(terms):
    print("  Morph...",end=" ")
    def ng(t,n=3):
        c=t.replace(' ',''); return set(c[i:i+n] for i in range(len(c)-n+1))
    mx={}
    for i in range(len(terms)):
        n1=ng(terms[i])
        for j in range(i+1,len(terms)):
            n2=ng(terms[j])
            if not n1 or not n2: continue
            s=len(n1&n2)/len(n1|n2)
            if s>0.05: mx[(terms[i],terms[j])]=s; mx[(terms[j],terms[i])]=s
    print("%d" % (len(mx)//2)); return mx

def build_graph(terms,ppmi,morph,alpha=0.3,beta=0.7,theta=0.6,max_nb=12):
    ae=[]
    for i in range(len(terms)):
        for j in range(i+1,len(terms)):
            t1,t2=terms[i],terms[j]
            w=alpha*morph.get((t1,t2),0)+beta*ppmi.get((t1,t2),0)
            if w>theta: ae.append((t1,t2,w))
    nb=defaultdict(list)
    for t1,t2,w in ae: nb[t1].append((t2,w)); nb[t2].append((t1,w))
    kept=set()
    for node,nbs in nb.items():
        nbs.sort(key=lambda x:-x[1])
        for n,w in nbs[:max_nb]: kept.add((min(node,n),max(node,n),w))
    G=nx.Graph(); G.add_nodes_from(terms)
    for t1,t2,w in kept: G.add_edge(t1,t2,weight=w)
    print("  theta=%.2f, max_nb=%d -> %d qirra" % (theta,max_nb,G.number_of_edges()))
    return G

def sa_expand(G,q_terms,d=0.8,theta=0.35,T=2,max_k=5):
    act=defaultdict(float)
    for qt in q_terms:
        for node in G.nodes():
            if qt in node or node in qt: act[node]=max(act[node],1.0)
        if qt in G: act[qt]=1.0
    if not act: return {}
    src=set(act.keys())
    for _ in range(T):
        na=defaultdict(float)
        for node in G.nodes():
            if node in src: na[node]=1.0; continue
            s=sum(G[nb2][node]['weight']*act[nb2] for nb2 in G.neighbors(node))
            na[node]=d*s
        act=na
    cands=[(t,a) for t,a in act.items() if t not in src and a>theta]
    cands.sort(key=lambda x:-x[1])
    return dict(cands[:max_k])

class BM25:
    def __init__(s,chunks,k1=1.5,b=0.75):
        s.N=len(chunks); s.k1=k1; s.b=b
        s.tok=[c["text"].lower().split() for c in chunks]
        s.dl=[len(dd) for dd in s.tok]; s.avgdl=sum(s.dl)/max(s.N,1)
        s.dff=defaultdict(int)
        for dd in s.tok:
            for w in set(dd): s.dff[w]+=1
        s.tff=[Counter(dd) for dd in s.tok]
    def idf(s,t): return math.log((s.N-s.dff.get(t,0)+.5)/(s.dff.get(t,0)+.5)+1)
    def st(s,t,i):
        tf=s.tff[i].get(t,0)
        if tf==0: return 0
        return s.idf(t)*tf*(s.k1+1)/(tf+s.k1*(1-s.b+s.b*s.dl[i]/s.avgdl))
    def search(s,qt,expanded=None,lam=0.3,top_k=10):
        sc=[]
        for i in range(s.N):
            o=sum(s.st(w,i) for q in qt for w in q.split())
            e=0
            if expanded:
                for t,a in expanded.items(): e+=a*sum(s.st(w,i) for w in t.split())
            sc.append((i,o+lam*e))
        sc.sort(key=lambda x:-x[1]); return sc[:top_k]

class Dense:
    def __init__(s,chunks,mn="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        s.model=None
        try:
            from sentence_transformers import SentenceTransformer
            print("  Model: %s" % mn)
            s.model=SentenceTransformer(mn)
            texts=[c["text"][:512] for c in chunks]
            print("  Encoding %d chunks..." % len(chunks), end=" ")
            s.embs=s.model.encode(texts,show_progress_bar=False,batch_size=64)
            norms=np.linalg.norm(s.embs,axis=1,keepdims=True)
            s.embs=s.embs/(norms+1e-8)
            print("OK")
        except ImportError:
            print("  [!] pip install sentence-transformers")
    def search(s,query,top_k=10):
        if not s.model: return [(0,0.0)]*top_k
        qe=s.model.encode([query]); qe=qe/(np.linalg.norm(qe)+1e-8)
        sc=np.dot(s.embs,qe.T).flatten()
        idx=np.argsort(sc)[::-1][:top_k]
        return [(int(i),float(sc[i])) for i in idx]

def rrf(rl,k=60,top_k=10):
    sc=defaultdict(float)
    for r in rl:
        for rank,(did,_) in enumerate(r): sc[did]+=1.0/(k+rank+1)
    return sorted(sc.items(),key=lambda x:-x[1])[:top_k]

def ndcg(r,rel,k=10):
    d=sum((2**rel.get(i,0)-1)/math.log2(j+2) for j,(i,_) in enumerate(r[:k]))
    il=sorted(rel.values(),reverse=True)[:k]
    id_=sum((2**v-1)/math.log2(j+2) for j,v in enumerate(il))
    return d/id_ if id_>0 else 0.0

def mrr(r,rel):
    for i,(idx,_) in enumerate(r):
        if rel.get(idx,0)>0: return 1/(i+1)
    return 0.0

def mapk(r,rel,k=10):
    nr=sp=0
    for i,(idx,_) in enumerate(r[:k]):
        if rel.get(idx,0)>0: nr+=1; sp+=nr/(i+1)
    tr=sum(1 for v in rel.values() if v>0)
    return sp/tr if tr>0 else 0.0

def create_queries(chunks):
    sample=[
        ("mehnat shartnomasi",["mehnat shartnomasi"]),
        ("jinoyat jazosi",["jinoyat","jazosi"]),
        ("nikoh shartnomasi",["nikoh shartnomasi"]),
        ("uy-joy ijarasi",["uy-joy","ijarasi"]),
        ("yer uchastkasi",["yer uchastkasi"]),
        ("fuqarolik huquqi",["fuqarolik","huquqi"]),
        ("ish kelishuvi buzilishi",["ish","kelishuvi"]),
        ("kompensatsiya miqdori",["kompensatsiya","miqdori"]),
        ("bolalar tarbiyasi",["bolalar","tarbiyasi"]),
        ("mulk egasi huquqi",["mulk","egasi"]),
        ("jazo muddati",["jazo","muddati"]),
        ("sudga shikoyat",["sudga","shikoyat"]),
        ("vasiylik huquqi",["vasiylik","huquqi"]),
        ("ijaraga oluvchi",["ijaraga","oluvchi"]),
        ("arenda shartnomasi",["arenda shartnomasi"]),
        ("pensiya tayinlash",["pensiya","tayinlash"]),
        ("kafolat kompensatsiya",["kafolat","kompensatsiya"]),
        ("ota-ona majburiyati",["ota-ona","majburiyati"]),
        ("sud qarori",["sud","qarori"]),
        ("er-xotin mol-mulki",["er-xotin","mol-mulki"]),
    ]
    qs=[]
    for text,qt in sample:
        rel={}
        for i,c in enumerate(chunks):
            cl=c["text"].lower()
            m=sum(1 for q in qt if q in cl)
            if len(qt)==1:
                if m>=1: rel[i]=2
            elif m>=2: rel[i]=2
            elif m==1 and len(qt)>2: rel[i]=1
        if rel: qs.append((text,qt,rel))
    print("  %d so'rov" % len(qs)); return qs

def evaluate(bm25,dense,G,queries,output_dir):
    print("\n" + "="*60)
    print("NATIJALAR - 8 MODEL")
    print("="*60 + "\n")

    def run(name, func):
        rs = [func(q,qt,rel) for q,qt,rel in queries]
        avg_n = np.mean([ndcg(r,rel) for r,(_,_,rel) in zip(rs,queries)])
        avg_m = np.mean([mrr(r,rel) for r,(_,_,rel) in zip(rs,queries)])
        avg_a = np.mean([mapk(r,rel) for r,(_,_,rel) in zip(rs,queries)])
        std_n = np.std([ndcg(r,rel) for r,(_,_,rel) in zip(rs,queries)])
        return name, avg_n, std_n, avg_m, avg_a, rs

    results = []

    # 1. BM25
    results.append(run("BM25", lambda q,qt,rel: bm25.search(qt,None,0)))

    # 2. BM25+QE
    def bm25qe(q,qt,rel):
        exp=sa_expand(G,qt); return bm25.search(qt,exp,0.3)
    results.append(run("BM25+QE", bm25qe))

    # 3-8 dense
    if dense and dense.model:
        results.append(run("Dense", lambda q,qt,rel: dense.search(q)))

        def rrf_bd(q,qt,rel):
            return rrf([bm25.search(qt,None,0,20),dense.search(q,20)])
        results.append(run("RRF(BM25+Dense)", rrf_bd))

        def rrf_bqd(q,qt,rel):
            exp=sa_expand(G,qt)
            return rrf([bm25.search(qt,exp,0.3,20),dense.search(q,20)])
        results.append(run("RRF(BM25+QE+Dense)", rrf_bqd))

        def dqe(q,qt,rel):
            exp=sa_expand(G,qt,max_k=3)
            eq=q+" "+" ".join(exp.keys())
            return dense.search(eq)
        results.append(run("Dense+QE", dqe))

        def rrf3(q,qt,rel):
            exp=sa_expand(G,qt)
            return rrf([bm25.search(qt,None,0,20),bm25.search(qt,exp,0.3,20),dense.search(q,20)])
        results.append(run("RRF(3-way)", rrf3))

    # Jadval
    header = "  %-25s %9s %9s %9s" % ("Model","nDCG@10","MRR","MAP")
    print(header)
    print("  " + "-"*55)
    
    out = {}
    for name,an,sn,am,aa,_ in results:
        print("  %-25s %8.4f  %8.4f  %8.4f" % (name,an,am,aa))
        out[name]={"nDCG@10":round(an,4),"std":round(sn,4),"MRR":round(am,4),"MAP":round(aa,4)}

    # Best vs BM25
    best = max(results, key=lambda x: x[1])
    if best[0] != "BM25" and len(queries)>2:
        bs=[ndcg(r,rel) for r,(_,_,rel) in zip(best[5],queries)]
        base=[ndcg(r,rel) for r,(_,_,rel) in zip(results[0][5],queries)]
        t,p=stats.ttest_rel(bs,base)
        print("\n  %s vs BM25: t=%.3f, p=%.4f" % (best[0],t,p))

    # Per-query
    print("\n  %-25s %6s %6s %6s %6s  Expanded" % ("Query","BM25","QE","Dense","RRF3"))
    print("  " + "-"*80)

    for q,qt,rel in queries:
        s1=ndcg(bm25.search(qt,None,0),rel)
        exp=sa_expand(G,qt)
        s2=ndcg(bm25.search(qt,exp,0.3),rel)
        s3=0; s4=0
        if dense and dense.model:
            dr=dense.search(q,20)
            s3=ndcg(dr,rel)
            s4=ndcg(rrf([bm25.search(qt,None,0,20),bm25.search(qt,exp,0.3,20),dr]),rel)
        es=", ".join("%s(%.2f)" % (t,a) for t,a in sorted(exp.items(),key=lambda x:-x[1])[:3])
        if not es: es="--"
        print("  %-25s %6.3f %6.3f %6.3f %6.3f  %s" % (q,s1,s2,s3,s4,es))

    # Save
    with open(os.path.join(output_dir,"results_v3.json"),'w',encoding='utf-8') as f:
        json.dump(out,f,indent=2,ensure_ascii=False)

    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pdf-dir",default="./pdfs")
    parser.add_argument("--output",default="./results_v3")
    parser.add_argument("--no-dense",action="store_true")
    args=parser.parse_args()
    os.makedirs(args.output,exist_ok=True)

    print("\n" + "="*60 + "\n1. PDF\n" + "="*60)
    ts=load_pdfs(args.pdf_dir)
    if not ts: return

    print("\n" + "="*60 + "\n2. Chunk\n" + "="*60)
    ch=chunk_all(ts)
    with open(os.path.join(args.output,"chunks.json"),'w',encoding='utf-8') as f:
        json.dump(ch,f,ensure_ascii=False,indent=2)

    print("\n" + "="*60 + "\n3. Terminlar\n" + "="*60)
    terms=extract_terms(ch)

    print("\n" + "="*60 + "\n4. Signallar (Morph+PMI)\n" + "="*60)
    ppmi=compute_ppmi(terms,ch)
    morph=compute_morph(terms)

    print("\n" + "="*60 + "\n5. Graf\n" + "="*60)
    G=build_graph(terms,ppmi,morph)
    print("  %d tugun, %d qirra" % (G.number_of_nodes(),G.number_of_edges()))

    for t in terms[:8]:
        if t in G and G.degree(t)>0:
            nbs=sorted(G[t].items(),key=lambda x:-x[1]['weight'])[:4]
            parts = ["%s(%.2f)" % (n,w['weight']) for n,w in nbs]
            print("    %s -> %s" % (t, ", ".join(parts)))

    bm25=BM25(ch)

    dense=None
    if not args.no_dense:
        print("\n" + "="*60 + "\n6. Dense\n" + "="*60)
        dense=Dense(ch)

    print("\n" + "="*60 + "\n7. Queries\n" + "="*60)
    qs=create_queries(ch)

    evaluate(bm25,dense,G,qs,args.output)
    nx.write_gexf(G,os.path.join(args.output,"graph_v3.gexf"))

    print("\n" + "="*60)
    print("TAYYOR! -> %s/" % args.output)
    print("="*60)

if __name__=="__main__":
    main()