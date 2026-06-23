"""
V7: Lug'at QE + Learning-to-Rank re-ranker
============================================
Arxitektura:
  So'rov → Lug'at QE → BM25 top-20 → Re-Ranker model → Yakuniy top-10

python all_v7.py --pdf-dir ./pdfs
python all_v7.py --pdf-dir ./pdfs --no-dense
"""
import os,re,json,math,argparse
from collections import Counter,defaultdict
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

STOP={'va','yoki','ham','esa','bilan','uchun','shu','bu','bir','har','boʻlgan','boʻlsa','kerak','mumkin','shart','tartibda','asosida','muvofiq','koʻra','binoan','hamda','qilinadi','etiladi','belgilanadi','oʻzbekiston','respublikasining','qonunchilik','qonunchilikda','nazarda','tutilgan','taqdirda','toʻgʻrisida','toʻgʻrisidagi','boʻyicha','holda','hollar','hollarda','modda','bob','qism','boʻlim','kiritilgan','koʻrsatilgan','belgilangan','oʻzgartirishlar'}

DICT = [
    ("ishdan haydasalar","mehnat shartnomasi bekor qilish",1.0),
    ("ishdan haydash","mehnat shartnomasi bekor qilish",1.0),
    ("ishdan bo'shatish","mehnat shartnomasi bekor qilish",1.0),
    ("ishdan bo'shash","mehnat shartnomasi bekor qilish",0.9),
    ("ishdan ketish","mehnat shartnomasi bekor qilish",0.9),
    ("ishdan ketsa","mehnat shartnomasi bekor qilish",0.9),
    ("ish haqini bermayapti","mehnat haqi toʻlash",1.0),
    ("ish haqi","mehnat haqi",1.0),
    ("oylik","mehnat haqi",0.9),
    ("maosh","mehnat haqi",0.9),
    ("dekretga chiqish","homiladorlik tug'ruq ta'tili",1.0),
    ("dekret","homiladorlik tug'ruq ta'tili",1.0),
    ("sinov muddati","sinov muddati",1.0),
    ("ishga qabul","mehnat shartnomasi tuzish",0.9),
    ("ishchi","xodim",0.9),
    ("ish kelishuvi","mehnat shartnomasi",1.0),
    ("xabar bermay","ogohlantirmasdan bekor qilish",0.9),
    ("o'z ixtiyori","xodim tashabbusi",0.9),
    ("ixtiyori bilan","xodim tashabbusi",0.9),
    ("qisqartirish","xodimlar soni qisqartirish",0.9),
    ("pensiya","pensiya ta'minoti",0.9),
    ("nafaqaga chiqish","pensiya tayinlash",0.9),
    ("kafolat","kafolatlar kompensatsiyalar",0.8),
    ("ajrashish","nikohni bekor qilish",1.0),
    ("ajrashganda","nikoh bekor qilinganda",1.0),
    ("ajrashmoq","nikohni bekor qilish",1.0),
    ("nafaqa","alimentlar",1.0),
    ("xotin nafaqa","aliment undirilishi",0.9),
    ("bolalar kimga","farzand tarbiyasi",0.9),
    ("bola asrash","farzandlikka olish",1.0),
    ("farzand asrash","farzandlikka olish",1.0),
    ("er-xotin mulki","er-xotinning umumiy mol-mulki",1.0),
    ("mol-mulkini bo'lish","umumiy mulkni bo'lish",0.9),
    ("vasiylik","vasiylik homiylik",0.9),
    ("homiylik","vasiylik homiylik",0.9),
    ("ota-ona majburiyati","ota-onaning farzandlar oldidagi majburiyatlari",1.0),
    ("o'g'irlik","o'g'irlik",1.0),
    ("urish","tana shikastlanishi",0.9),
    ("kaltaklash","tana shikastlanishi",0.9),
    ("urish-janjal","tana shikastlanishi",0.9),
    ("firibgarlik","firibgarlik",1.0),
    ("aldash","firibgarlik",0.8),
    ("pora","pora olish",1.0),
    ("pora berish","pora berish",1.0),
    ("necha yil beradi","ozodlikdan mahrum qilish",0.8),
    ("shartli jazo","jazoni shartli tayinlash",1.0),
    ("voyaga yetmagan","voyaga yetmaganlar javobgarligi",1.0),
    ("kvartira sotib olish","turar joy oldi-sotdi shartnomasi",1.0),
    ("kvartira olish","turar joy oldi-sotdi",1.0),
    ("uy ijarasi","turar joyni ijaraga berish",1.0),
    ("ijara to'lamasam","ijara haqini toʻlash",0.9),
    ("ijarasini to'lamasam","ijara haqini toʻlash shartnomani bekor qilish",0.9),
    ("uydan haydash","turar joydan koʻchirish",1.0),
    ("uydan chiqarish","turar joydan koʻchirish",1.0),
    ("qarz bermay","majburiyat bajarmay undiruv",0.9),
    ("sud qilish","da'vo ariza berish",0.9),
    ("sudga berish","da'vo ariza berish",0.9),
    ("meros bo'lish","merosni bo'lish",1.0),
    ("meros","meros huquqi",0.9),
    ("shartnomani buzish","shartnomani bekor qilish",1.0),
    ("shartnoma buzilishi","shartnomaning bekor qilinishi",1.0),
    ("da'vo muddati","da'vo muddati",1.0),
    ("mulk himoyasi","mulk huquqini himoya qilish",1.0),
    ("yo'l qoidasi","transport harakati qoidalari",1.0),
    ("yo'l qoidasini buzganlik","transport qoidalarini buzish",1.0),
    ("jarima","jarima solish",1.0),
    ("shtraf","jarima",1.0),
    ("ichkilik ichib","mast holda transport boshqarish",1.0),
    ("mashinaga o'tirsa","transport vositasini boshqarish",0.8),
    ("mayda bezorilik","mayda bezorilik",1.0),
    ("bezorilik","mayda bezorilik",0.9),
    ("ayollar imtiyozi","ayollar kafolatlari",0.9),
    ("imtiyozlar","kafolatlar imtiyozlar",0.9),
    ("sudga shikoyat","apellyatsiya shikoyati",0.9),
]

HARD_QUERIES = [
    {"query":"ishdan haydasalar nima qilaman","q_terms":["ishdan","haydasalar"],"formal_terms":["mehnat shartnomasi","bekor qilish","ishga tiklash"],"intent":"procedural","codes":["Mehnat"]},
    {"query":"ish haqini bermayapti qayerga murojaat qilaman","q_terms":["ish","haqini","bermayapti"],"formal_terms":["mehnat haqi","ish haqi","mehnat nizolari"],"intent":"procedural","codes":["Mehnat"]},
    {"query":"dekretga chiqish tartibi","q_terms":["dekretga","chiqish"],"formal_terms":["homiladorlik","bola parvarishi"],"intent":"procedural","codes":["Mehnat"]},
    {"query":"xabar bermay ishdan ketsa bo'ladimi","q_terms":["xabar","bermay","ishdan","ketsa"],"formal_terms":["mehnat shartnomasi","ogohlantirish","bekor qilish"],"intent":"factual","codes":["Mehnat"]},
    {"query":"sinov muddatida ishchi huquqlari","q_terms":["sinov","muddatida","ishchi"],"formal_terms":["sinov muddati","mehnat shartnomasi"],"intent":"factual","codes":["Mehnat"]},
    {"query":"o'z ixtiyori bilan ishdan ketish","q_terms":["ixtiyori","ishdan","ketish"],"formal_terms":["mehnat shartnomasi","bekor qilish","tashabbusi"],"intent":"procedural","codes":["Mehnat"]},
    {"query":"ajrashganda bolalar kimga qoladi","q_terms":["ajrashganda","bolalar","kimga"],"formal_terms":["nikoh","farzand","tarbiya","vasiylik"],"intent":"factual","codes":["Oila"]},
    {"query":"xotin nafaqa olishi mumkinmi","q_terms":["xotin","nafaqa"],"formal_terms":["aliment","moddiy"],"intent":"factual","codes":["Oila"]},
    {"query":"ajrashish uchun kerakli hujjatlar","q_terms":["ajrashish","hujjatlar"],"formal_terms":["nikoh","bekor qilish","ariza"],"intent":"procedural","codes":["Oila"]},
    {"query":"er-xotin mol-mulkini bo'lish","q_terms":["er-xotin","mol-mulkini","bo'lish"],"formal_terms":["umumiy mulk","nikoh","ulush"],"intent":"procedural","codes":["Oila"]},
    {"query":"bola asrash uchun nima kerak","q_terms":["bola","asrash"],"formal_terms":["farzandlikka olish","vasiylik","homiylik"],"intent":"procedural","codes":["Oila"]},
    {"query":"o'g'irlik qilsa necha yil beradi","q_terms":["o'g'irlik","necha","yil"],"formal_terms":["o'g'irlik","ozodlikdan mahrum","jazo"],"intent":"consequence","codes":["Jinoyat"]},
    {"query":"urish-janjalda nima jazo bo'ladi","q_terms":["urish","janjal","jazo"],"formal_terms":["tana shikastlash","ozodlikdan mahrum","jarima"],"intent":"consequence","codes":["Jinoyat"]},
    {"query":"firibgarlik uchun javobgarlik","q_terms":["firibgarlik","javobgarlik"],"formal_terms":["firibgarlik","jazo","ozodlikdan mahrum"],"intent":"consequence","codes":["Jinoyat"]},
    {"query":"pora berish va olish jazosi","q_terms":["pora","berish","olish"],"formal_terms":["pora olish","pora berish","mansabdor"],"intent":"consequence","codes":["Jinoyat"]},
    {"query":"shartli jazo nima degani","q_terms":["shartli","jazo"],"formal_terms":["jazo tayinlash","shartli","ozodlikdan mahrum"],"intent":"factual","codes":["Jinoyat"]},
    {"query":"kvartira sotib olish tartibi","q_terms":["kvartira","sotib","olish"],"formal_terms":["turar joy","oldi-sotdi","mulk huquqi"],"intent":"procedural","codes":["Uy-joy"]},
    {"query":"uy ijarasini to'lamasam nima bo'ladi","q_terms":["ijarasini","to'lamasam"],"formal_terms":["ijara haqini","shartnomani bekor qilish"],"intent":"consequence","codes":["Uy-joy"]},
    {"query":"uydan haydash mumkinmi","q_terms":["uydan","haydash"],"formal_terms":["turar joydan","koʻchirish","bekor qilish"],"intent":"factual","codes":["Uy-joy"]},
    {"query":"qarz bermay qo'ysa sud qilish","q_terms":["qarz","bermay","sud"],"formal_terms":["majburiyat","undiruv"],"intent":"procedural","codes":["Fuqarolik"]},
    {"query":"meros bo'lish tartibi","q_terms":["meros","bo'lish"],"formal_terms":["meros","vasiyatnoma"],"intent":"procedural","codes":["Fuqarolik"]},
    {"query":"shartnomani buzish oqibatlari","q_terms":["shartnomani","buzish","oqibatlari"],"formal_terms":["shartnoma","bekor qilish","zarar","kompensatsiya"],"intent":"consequence","codes":["Fuqarolik"]},
    {"query":"da'vo muddati o'tib ketsa","q_terms":["da'vo","muddati","o'tib"],"formal_terms":["da'vo muddati","muddatni tiklash"],"intent":"temporal","codes":["Fuqarolik"]},
    {"query":"yo'l qoidasini buzganlik jarimalari","q_terms":["yo'l","qoidasini","buzganlik"],"formal_terms":["transport","jarima"],"intent":"consequence","codes":["Mamuriy"]},
    {"query":"ichkilik ichib mashinaga o'tirsa","q_terms":["ichkilik","ichib","mashinaga"],"formal_terms":["mast holda","transport","boshqarish"],"intent":"consequence","codes":["Mamuriy"]},
    {"query":"mayda bezorilik jazosi","q_terms":["mayda","bezorilik"],"formal_terms":["mayda bezorilik","qamoq"],"intent":"consequence","codes":["Mamuriy"]},
    {"query":"voyaga yetmagan bolaning javobgarligi","q_terms":["voyaga","yetmagan","javobgarligi"],"formal_terms":["voyaga yetmagan","javobgarlik"],"intent":"factual","codes":["Jinoyat","Mamuriy"]},
    {"query":"ayollar uchun qanday imtiyozlar bor","q_terms":["ayollar","imtiyozlar"],"formal_terms":["ayollar","homilador","kafolat"],"intent":"factual","codes":["Mehnat","Oila"]},
    {"query":"mulk huquqini himoya qilish","q_terms":["mulk","himoya"],"formal_terms":["mulk huquqi","himoya","buzilish"],"intent":"procedural","codes":["Fuqarolik","Uy-joy"]},
    {"query":"pensiya tayinlash tartibi","q_terms":["pensiya","tayinlash"],"formal_terms":["pensiya","ta'minlash"],"intent":"procedural","codes":["Mehnat"]},
]

# === PDF, CHUNK ===
def load_pdfs(d):
    import pdfplumber
    nm={"fuqarolik":"Fuqarolik kodeksi","jinoyat":"Jinoyat kodeksi","mehnat":"Mehnat kodeksi","oila":"Oila kodeksi","soliq":"Soliq kodeksi","mamuriy":"Mamuriy javobgarlik kodeksi","yer":"Yer kodeksi","uyjoy":"Uy-joy kodeksi","uy-joy":"Uy-joy kodeksi","saylov":"Saylov kodeksi"}
    ts={}
    for f in sorted(x for x in os.listdir(d) if x.endswith('.pdf')):
        b=os.path.splitext(f)[0].lower();n=next((v for k,v in nm.items() if k in b),b)
        print("  %s..."%f,end=" ");pp=[]
        with pdfplumber.open(os.path.join(d,f)) as pdf:
            for p in pdf.pages:
                t=p.extract_text()
                if t:pp.append(t)
        txt="\n".join(pp)
        if len(txt)<100:print("XATO");continue
        ts[b]={"name":n,"text":txt};print("OK - %d soz"%len(txt.split()))
    return ts

def chunk_all(ts):
    pat=r'(\d+[\d\-]*\s*-\s*modda[\.\s])';chs=[]
    for cid,info in ts.items():
        parts=re.split(pat,info["text"],flags=re.IGNORECASE);cc=[];i=0
        if parts and not re.match(pat,parts[0],re.IGNORECASE):
            h=re.sub(r'\s+',' ',parts[0]).strip()
            if len(h)>50:cc.append({"code":info["name"],"article":"sarlavha","text":h})
            i=1
        while i<len(parts)-1:
            mk=parts[i].strip();bd=parts[i+1].strip() if i+1<len(parts) else ""
            fl=re.sub(r'\s+',' ',mk+" "+bd).strip()
            if len(fl)>20:
                nm2=re.match(r'(\d+[\d\-]*)',mk)
                cc.append({"code":info["name"],"article":("%s-modda"%nm2.group(1)) if nm2 else "?","text":fl})
            i+=2
        chs.extend(cc);print("  %s: %d chunk"%(info["name"],len(cc)))
    print("  JAMI: %d"%len(chs));return chs

# === LUG'AT QE ===
def dict_expand(query_text, q_terms):
    result={}; ql=query_text.lower(); qt_set=set(w.lower() for w in q_terms)
    for colloquial,formal,weight in DICT:
        if colloquial.lower() in ql or colloquial.lower() in qt_set:
            for word in formal.lower().split():
                if len(word)>=3 and word not in STOP and word not in qt_set:
                    result[word]=max(result.get(word,0),weight)
    return result

# === BM25 ===
class BM25:
    def __init__(s,chunks,k1=1.5,b=0.75):
        s.N=len(chunks);s.k1=k1;s.b=b;s.chunks=chunks
        s.tok=[c["text"].lower().split() for c in chunks]
        s.dl=[len(d) for d in s.tok];s.avgdl=sum(s.dl)/max(s.N,1)
        s.dff=defaultdict(int)
        for d in s.tok:
            for w in set(d):s.dff[w]+=1
        s.tff=[Counter(d) for d in s.tok]
    def idf(s,t):return math.log((s.N-s.dff.get(t,0)+.5)/(s.dff.get(t,0)+.5)+1)
    def st(s,t,i):
        tf=s.tff[i].get(t,0)
        if tf==0:return 0
        return s.idf(t)*tf*(s.k1+1)/(tf+s.k1*(1-s.b+s.b*s.dl[i]/s.avgdl))
    def search(s,qt,expanded=None,lam=0.7,top_k=20):
        sc=[]
        for i in range(s.N):
            o=sum(s.st(w,i) for q in qt for w in q.split())
            e=0
            if expanded:
                for t,a in expanded.items():e+=a*s.st(t,i)
            sc.append((i,o+lam*e))
        sc.sort(key=lambda x:-x[1]);return sc[:top_k]

# === Dense ===
class Dense:
    def __init__(s,chunks,mn="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        s.model=None
        try:
            from sentence_transformers import SentenceTransformer
            print("  Model: %s"%mn);s.model=SentenceTransformer(mn)
            texts=[c["text"][:512] for c in chunks]
            print("  Encoding %d chunks..."%len(chunks),end=" ")
            s.embs=s.model.encode(texts,show_progress_bar=False,batch_size=64)
            norms=np.linalg.norm(s.embs,axis=1,keepdims=True);s.embs=s.embs/(norms+1e-8)
            print("OK")
        except ImportError:print("  [!] pip install sentence-transformers")
    def search(s,query,top_k=20):
        if not s.model:return [(0,0.0)]*top_k
        qe=s.model.encode([query]);qe=qe/(np.linalg.norm(qe)+1e-8)
        sc=np.dot(s.embs,qe.T).flatten();idx=np.argsort(sc)[::-1][:top_k]
        return [(int(i),float(sc[i])) for i in idx]

def rrf(rl,k=60,top_k=10):
    sc=defaultdict(float)
    for r in rl:
        for rank,(did,_) in enumerate(r):sc[did]+=1.0/(k+rank+1)
    return sorted(sc.items(),key=lambda x:-x[1])[:top_k]

# ============================================================
# RE-RANKER MODEL — Intellektual qayta reytinglash
# ============================================================

def compute_features(query_text, q_terms, doc_idx, bm25, dict_terms, dense=None):
    """
    Har bir (so'rov, hujjat) juftligi uchun xususiyatlar vektori.
    Bu sening modelingning "ko'zi" — shu xususiyatlar asosida qaror qiladi.
    """
    doc_text = bm25.chunks[doc_idx]["text"].lower()
    doc_words = set(doc_text.split())
    doc_code = bm25.chunks[doc_idx]["code"].lower()
    q_words = set(w.lower() for qt in q_terms for w in qt.split())
    
    features = []
    
    # F1: BM25 ball (original so'rov)
    bm25_orig = sum(bm25.st(w, doc_idx) for qt in q_terms for w in qt.split())
    features.append(bm25_orig)
    
    # F2: BM25 ball (lug'at terminlari bilan)
    bm25_dict = sum(dict_terms.get(w, 0) * bm25.st(w, doc_idx) for w in dict_terms)
    features.append(bm25_dict)
    
    # F3: So'rov-hujjat so'z overlap (original)
    overlap_orig = len(q_words & doc_words) / max(len(q_words), 1)
    features.append(overlap_orig)
    
    # F4: Lug'at terminlari — nechtasi hujjatda bor
    dict_match = sum(1 for t in dict_terms if t in doc_text) / max(len(dict_terms), 1)
    features.append(dict_match)
    
    # F5: Lug'at terminlari — vaznli match
    dict_weighted = sum(dict_terms[t] for t in dict_terms if t in doc_text) / max(len(dict_terms), 1)
    features.append(dict_weighted)
    
    # F6: Hujjat uzunligi (normalizatsiya qilingan)
    features.append(len(doc_text.split()) / bm25.avgdl)
    
    # F7: IDF o'rtachasi — so'rovdagi so'zlarning hujjatdagi IDF qiymati
    q_idf = np.mean([bm25.idf(w) for qt in q_terms for w in qt.split()]) if q_terms else 0
    features.append(q_idf)
    
    # F8: Formal termin zichligi — hujjatda qancha rasmiy termin bor
    formal_count = 0
    for _,formal,_ in DICT:
        for fw in formal.lower().split():
            if len(fw) >= 4 and fw in doc_text:
                formal_count += 1
                break
    features.append(formal_count / 10.0)
    
    # F9: Kodeks nomi so'rovga mosmi (oddiy heuristik)
    code_relevance = 0.0
    query_lower = query_text.lower()
    if "mehnat" in query_lower or "ish" in query_lower:
        if "mehnat" in doc_code: code_relevance = 1.0
    elif "ajrash" in query_lower or "nikoh" in query_lower or "bola" in query_lower or "er-xotin" in query_lower:
        if "oila" in doc_code: code_relevance = 1.0
    elif "jinoyat" in query_lower or "o'g'irlik" in query_lower or "pora" in query_lower or "jazo" in query_lower:
        if "jinoyat" in doc_code: code_relevance = 1.0
    elif "uy" in query_lower or "kvartira" in query_lower or "ijara" in query_lower:
        if "uy-joy" in doc_code: code_relevance = 1.0
    elif "yo'l" in query_lower or "bezorilik" in query_lower or "ichkilik" in query_lower:
        if "mamuriy" in doc_code or "javobgarlik" in doc_code: code_relevance = 1.0
    elif "qarz" in query_lower or "meros" in query_lower or "shartnoma" in query_lower or "mulk" in query_lower:
        if "fuqarolik" in doc_code: code_relevance = 1.0
    features.append(code_relevance)
    
    # F10: Combined score = F1 + F2 (BM25 original + dict)
    features.append(bm25_orig + bm25_dict)
    
    # F11: Dense score (agar mavjud bo'lsa)
    dense_score = 0.0
    if dense and dense.model:
        qe = dense.model.encode([query_text])
        qe = qe / (np.linalg.norm(qe) + 1e-8)
        dense_score = float(np.dot(dense.embs[doc_idx], qe.T).flatten()[0])
    features.append(dense_score)
    
    return features

FEATURE_NAMES = [
    "BM25_orig", "BM25_dict", "overlap_orig", "dict_match_ratio",
    "dict_weighted", "doc_len_norm", "avg_idf", "formal_density",
    "code_relevance", "combined_bm25", "dense_score"
]


def train_reranker(bm25, dense, queries):
    """
    Leave-One-Out Cross-Validation bilan re-ranker o'rgatish va baholash.
    Har bir so'rov navbatma-navbat test bo'ladi, qolganlari train.
    """
    print("\n" + "="*60)
    print("RE-RANKER MODEL O'RGATISH (LOO-CV)")
    print("="*60)
    
    # Barcha so'rovlar uchun xususiyatlar va labellar
    all_data = []  # [(query_idx, doc_idx, features, label), ...]
    
    for qi, (q, qt, rel, intent) in enumerate(queries):
        dict_terms = dict_expand(q, qt)
        candidates = bm25.search(qt, dict_terms, lam=0.7, top_k=20)
        
        for doc_idx, bm25_score in candidates:
            feats = compute_features(q, qt, doc_idx, bm25, dict_terms, dense)
            label = 1 if rel.get(doc_idx, 0) >= 1 else 0
            all_data.append((qi, doc_idx, feats, label))
    
    print("  Training data: %d misollar (%d so'rov x ~20 hujjat)" % (len(all_data), len(queries)))
    pos = sum(1 for _,_,_,l in all_data if l == 1)
    neg = len(all_data) - pos
    print("  Pos: %d (%.1f%%), Neg: %d (%.1f%%)" % (pos, 100*pos/len(all_data), neg, 100*neg/len(all_data)))
    
    # Leave-One-Out: har bir SO'ROV navbatma-navbat test
    reranked_scores = []  # har bir so'rov uchun re-ranked nDCG
    dict_scores = []      # BM25+DICT nDCG (solishtirish uchun)
    bm25_scores = []      # BM25 nDCG
    rerank_runs = []      # YANGI: har so'rov uchun ReRank ranked ro'yxati (MRR/MAP/Recall uchun)
    
    feature_importances = np.zeros(len(FEATURE_NAMES))
    n_models = 0
    
    for qi, (q, qt, rel, intent) in enumerate(queries):
        # Train: boshqa barcha so'rovlar
        train_X = [d[2] for d in all_data if d[0] != qi]
        train_y = [d[3] for d in all_data if d[0] != qi]
        
        # Test: shu so'rov
        test_data = [(d[1], d[2]) for d in all_data if d[0] == qi]
        
        if sum(train_y) < 2 or len(set(train_y)) < 2:
            # Yetarli training data yo'q — BM25+DICT natijasini ishlatish
            dict_terms = dict_expand(q, qt)
            res = bm25.search(qt, dict_terms, lam=0.7, top_k=10)
            reranked_scores.append(ndcg(res, rel))
            dict_scores.append(ndcg(res, rel))
            bm25_scores.append(ndcg(bm25.search(qt, None, 0, top_k=10), rel))
            rerank_runs.append(res)  # YANGI
            continue
        
        # Model o'rgatish
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_X)
        
        model = LogisticRegression(
            C=1.0, 
            class_weight='balanced',  # kam mos hujjatlarni hisobga olish
            max_iter=1000,
            random_state=42
        )
        model.fit(X_train, train_y)
        
        # Xususiyat vaznlari yig'ish
        feature_importances += np.abs(model.coef_[0])
        n_models += 1
        
        # Test: re-rank
        if test_data:
            X_test = scaler.transform([d[1] for d in test_data])
            probs = model.predict_proba(X_test)[:, 1]
            
            # Re-rank: probability bo'yicha tartiblash
            reranked = sorted(zip([d[0] for d in test_data], probs), key=lambda x: -x[1])
            reranked_results = [(doc_idx, float(prob)) for doc_idx, prob in reranked[:10]]
            reranked_scores.append(ndcg(reranked_results, rel))
            rerank_runs.append(reranked_results)  # YANGI
        
        # BM25+DICT natijasi (solishtirish)
        dict_terms = dict_expand(q, qt)
        dict_res = bm25.search(qt, dict_terms, lam=0.7, top_k=10)
        dict_scores.append(ndcg(dict_res, rel))
        bm25_scores.append(ndcg(bm25.search(qt, None, 0, top_k=10), rel))
    
    # Xususiyat ahamiyati
    if n_models > 0:
        feature_importances /= n_models
        print("\n  XUSUSIYAT AHAMIYATI (o'rtacha |koeffitsiyent|):")
        sorted_feats = sorted(zip(FEATURE_NAMES, feature_importances), key=lambda x: -x[1])
        for fname, imp in sorted_feats:
            bar = "#" * int(imp * 10)
            print("    %-20s %6.3f %s" % (fname, imp, bar))
    
    return bm25_scores, dict_scores, reranked_scores, rerank_runs


def ndcg(r, rel, k=10):
    d = sum((2**rel.get(i,0)-1)/math.log2(j+2) for j,(i,_) in enumerate(r[:k]))
    il = sorted(rel.values(), reverse=True)[:k]
    id_ = sum((2**v-1)/math.log2(j+2) for j,v in enumerate(il))
    return d/id_ if id_ > 0 else 0.0

# ==== YANGI: MQOLA UCHUN QO'SHIMCHA METRIKALAR (MRR, MAP, Recall@10) ====
# Hammasi ndcg() bilan bir xil format: r = [(doc_idx, score), ...], rel = {doc_idx: grade}
def mrr(r, rel):
    for j,(i,_) in enumerate(r):
        if rel.get(i,0) > 0:
            return 1.0/(j+1)
    return 0.0

def ap(r, rel):
    nrel = sum(1 for v in rel.values() if v > 0)
    if nrel == 0: return 0.0
    hits = 0; s = 0.0
    for j,(i,_) in enumerate(r):
        if rel.get(i,0) > 0:
            hits += 1; s += hits/(j+1)
    return s/nrel

def recall(r, rel, k=10):
    nrel = sum(1 for v in rel.values() if v > 0)
    if nrel == 0: return 0.0
    return sum(1 for i,_ in r[:k] if rel.get(i,0) > 0)/nrel

def full_metrics(bm25, dense, queries, rerank_runs=None):
    """TABLE 2: har bir usul uchun nDCG@10, MRR, MAP, Recall@10 + BM25 ga nisbatan p-qiymat.
    Ranked ro'yxatlar shu yerda qayta hisoblanadi (BM25/DICT/Dense/RRF — deterministik)."""
    use_dense = bool(dense and getattr(dense, 'model', None))
    runs = {"BM25": [], "BM25+DICT": []}
    if use_dense:
        runs["Dense (multilingual)"] = []
        runs["RRF(BM25+Dense)"] = []
    rel_list = []
    for (q, qt, rel, intent) in queries:
        rel_list.append(rel)
        bl = bm25.search(qt, None, 0, top_k=10)
        dt = dict_expand(q, qt)
        dl = bm25.search(qt, dt, lam=0.7, top_k=10)
        runs["BM25"].append(bl)
        runs["BM25+DICT"].append(dl)
        if use_dense:
            de = dense.search(q, top_k=10)
            runs["Dense (multilingual)"].append(de)
            runs["RRF(BM25+Dense)"].append(rrf([bl, de], top_k=10))
    if rerank_runs is not None and len(rerank_runs) == len(queries):
        runs["BM25+DICT+ReRank"] = rerank_runs

    METRICS = {"nDCG@10": lambda r, rel: ndcg(r, rel, 10),
               "MRR": mrr, "MAP": ap, "Recall@10": lambda r, rel: recall(r, rel, 10)}
    base_q = [ndcg(runs["BM25"][i], rel_list[i], 10) for i in range(len(rel_list))]
    base_mean = float(np.mean(base_q))

    print("\n" + "="*78)
    print("TABLE 2 — TO'LIQ METRIKALAR (maqola uchun)")
    print("="*78)
    print("  %-26s %8s %7s %7s %8s %9s %8s" % ("Model","nDCG@10","MRR","MAP","Rec@10","vsBM25","p(t)"))
    print("  " + "-"*74)
    rows = {}
    for name, run in runs.items():
        vals = {m: float(np.mean([fn(run[i], rel_list[i]) for i in range(len(run))]))
                for m, fn in METRICS.items()}
        rows[name] = vals
        if name == "BM25":
            p, delta = "-", 0.0
        else:
            pq = [ndcg(run[i], rel_list[i], 10) for i in range(len(run))]
            _, pv = stats.ttest_rel(pq, base_q)
            p = "%.3g" % pv
            delta = (vals["nDCG@10"] - base_mean)/base_mean*100 if base_mean else 0.0
        print("  %-26s %8.4f %7.4f %7.4f %8.4f %+8.1f%% %8s" %
              (name, vals["nDCG@10"], vals["MRR"], vals["MAP"], vals["Recall@10"], delta, p))
    return rows

def lambda_sweep(bm25, queries, out="fig1_lambda_sweep.png"):
    """FIGURE 1: lug'at kengaytirish vazni lambda ni 0..1 oralig'ida o'zgartirib, nDCG@10 ni kuzatish."""
    grid = [round(0.1*i, 1) for i in range(11)]
    xs, ys = [], []
    for lam in grid:
        sc = []
        for (q, qt, rel, intent) in queries:
            dt = dict_expand(q, qt)
            sc.append(ndcg(bm25.search(qt, dt, lam=lam, top_k=10), rel, 10))
        xs.append(lam); ys.append(float(np.mean(sc)))
    print("\n" + "="*78)
    print("FIGURE 1 — LAMBDA-SWEEP (nDCG@10)")
    print("="*78)
    for x, y in zip(xs, ys):
        print("  lambda=%.1f   nDCG@10=%.4f" % (x, y))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        plt.plot(xs, ys, marker="o")
        plt.xlabel("Kengaytirish vazni \u03BB"); plt.ylabel("nDCG@10")
        plt.title("Lug'at kengaytirish vaznining retrieval sifatiga ta'siri")
        plt.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(out, dpi=200)
        print("  -> grafik saqlandi: %s" % out)
    except ImportError:
        print("  (matplotlib o'rnatilmagan; yuqoridagi raqamlardan grafik chizing)")
    return xs, ys

def create_queries(chunks):
    qs=[]
    for sq in HARD_QUERIES:
        rel={}
        for i,c in enumerate(chunks):
            cl=c["text"].lower()
            fm=sum(1 for ft in sq["formal_terms"] if ft.lower() in cl)
            cm=any(tc.lower() in c["code"].lower() for tc in sq["codes"])
            if fm>=2 and cm:rel[i]=2
            elif fm>=1 and cm:rel[i]=1
            elif fm>=2:rel[i]=1
        if rel:qs.append((sq["query"],sq["q_terms"],rel,sq["intent"]))
    print("  %d so'rov"%len(qs));return qs


def evaluate(bm25_scores, dict_scores, reranked_scores, queries):
    """Yakuniy natijalar jadvali"""
    
    print("\n" + "="*60)
    print("YAKUNIY NATIJALAR")
    print("="*60)
    
    models = {
        "BM25": bm25_scores,
        "BM25+DICT": dict_scores,
        "BM25+DICT+ReRank": reranked_scores,
    }
    
    print("\n  %-25s %9s %9s %9s" % ("Model", "nDCG@10", "std", "vs BM25"))
    print("  " + "-"*55)
    bm25_avg = np.mean(bm25_scores)
    for name, sc in models.items():
        avg = np.mean(sc)
        pct = "" if name == "BM25" else " %+.1f%%" % ((avg/max(bm25_avg,0.001)-1)*100)
        print("  %-25s %8.4f  %8.4f%s" % (name, avg, np.std(sc), pct))
    
    # T-tests
    print()
    t1, p1 = stats.ttest_rel(dict_scores, bm25_scores)
    print("  BM25+DICT vs BM25: t=%.3f, p=%.4f %s" % (t1, p1, "***" if p1<0.001 else "**" if p1<0.01 else "*" if p1<0.05 else "ns"))
    
    t2, p2 = stats.ttest_rel(reranked_scores, bm25_scores)
    print("  ReRank vs BM25: t=%.3f, p=%.4f %s" % (t2, p2, "***" if p2<0.001 else "**" if p2<0.01 else "*" if p2<0.05 else "ns"))
    
    t3, p3 = stats.ttest_rel(reranked_scores, dict_scores)
    print("  ReRank vs DICT: t=%.3f, p=%.4f %s" % (t3, p3, "***" if p3<0.001 else "**" if p3<0.01 else "*" if p3<0.05 else "ns"))
    
    # Intent bo'yicha
    print("\n  INTENT:")
    print("  %-15s %5s %8s %8s %8s" % ("Intent", "n", "BM25", "DICT", "ReRank"))
    print("  " + "-"*50)
    intents = sorted(set(sq[3] for sq in queries))
    for intent in intents:
        idx = [i for i, (_, _, _, it) in enumerate(queries) if it == intent]
        b = np.mean([bm25_scores[i] for i in idx])
        d = np.mean([dict_scores[i] for i in idx])
        r = np.mean([reranked_scores[i] for i in idx])
        print("  %-15s %5d %8.4f %8.4f %8.4f" % (intent, len(idx), b, d, r))
    
    # Per query
    print("\n  HAR BIR SO'ROV:")
    print("  %-32s %6s %6s %6s" % ("Query", "BM25", "DICT", "ReRnk"))
    print("  " + "-"*60)
    for qi, (q, qt, rel, intent) in enumerate(queries):
        s1 = bm25_scores[qi]
        s2 = dict_scores[qi]
        s3 = reranked_scores[qi]
        m = ""
        if s3 > s2 + 0.01: m = "RR+"
        elif s3 < s2 - 0.01: m = "RR-"
        elif s2 > s1 + 0.01: m = "D+"
        print("  [%4s] %-26s %6.3f %6.3f %6.3f %s" % (intent[:4], q[:26], s1, s2, s3, m))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdf-dir", default="./pdfs")
    p.add_argument("--output", default="./results_v7")
    p.add_argument("--no-dense", action="store_true")
    args = p.parse_args()
    os.makedirs(args.output, exist_ok=True)
    
    print("\n" + "="*60 + "\n1. PDF\n" + "="*60)
    ts = load_pdfs(args.pdf_dir)
    if not ts: return
    
    print("\n" + "="*60 + "\n2. Chunk\n" + "="*60)
    ch = chunk_all(ts)
    
    print("\n" + "="*60 + "\n3. So'rovlar\n" + "="*60)
    qs = create_queries(ch)
    
    bm25 = BM25(ch)
    
    dense = None
    if not args.no_dense:
        print("\n" + "="*60 + "\n4. Dense\n" + "="*60)
        dense = Dense(ch)
    
    # Re-ranker
    bm25_sc, dict_sc, rerank_sc, rerank_runs = train_reranker(bm25, dense, qs)

    evaluate(bm25_sc, dict_sc, rerank_sc, qs)

    # YANGI: maqola uchun to'liq metrikalar + lambda-sweep
    rows = full_metrics(bm25, dense, qs, rerank_runs)
    xs, ys = lambda_sweep(bm25, qs, out=os.path.join(args.output, "fig1_lambda_sweep.png"))

    # Save (kengaytirilgan: barcha metrikalar + lambda-sweep)
    out = {name: {m: round(float(v), 4) for m, v in vals.items()} for name, vals in rows.items()}
    out["_lambda_sweep"] = {"lambda": xs, "ndcg@10": [round(float(y), 4) for y in ys]}
    with open(os.path.join(args.output, "results_v7.json"), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*60)
    print("TAYYOR! -> %s/" % args.output)
    print("="*60)

if __name__ == "__main__":
    main()