"""
QIYIN SO'ROVLAR: foydalanuvchi oddiy tilda so'raydi, hujjat rasmiy tilda yozilgan
==================================================================================

Mantiq:
  Foydalanuvchi: "ishdan haydasalar nima qilaman?"
  Hujjatda:      "mehnat shartnomasi bekor qilinishi" (97-modda)
  BM25:          "haydasalar" so'zi hujjatda YO'Q → topmaydi
  QE:            "haydasalar" → graf → "mehnat shartnomasi bekor" → topadi

Ishlatish:
  from hard_queries import HARD_QUERIES, create_hard_queries
  queries = create_hard_queries(chunks)
"""

# Har bir so'rov:
#   "query"        — foydalanuvchi yozadigan so'rov (oddiy til)
#   "q_terms"      — BM25 ga beriladigan terminlar
#   "formal_terms" — hujjatda mavjud rasmiy terminlar (QE shu terminlarni topishi kerak)
#   "intent"       — so'rov turi (Procedural/Factual/Consequence/Temporal)
#   "target_codes" — qaysi kodekslardan javob kutiladi

HARD_QUERIES = [
    # === 1. MEHNAT SOHASIDA ===
    {
        "query": "ishdan haydasalar nima qilaman",
        "q_terms": ["ishdan", "haydasalar"],
        "formal_terms": ["mehnat shartnomasi", "bekor qilish", "ishga tiklash"],
        "intent": "procedural",
        "target_codes": ["Mehnat kodeksi"]
    },
    {
        "query": "ish haqini bermayapti qayerga murojaat qilaman",
        "q_terms": ["ish", "haqini", "bermayapti", "murojaat"],
        "formal_terms": ["mehnat haqi", "ish haqi", "toʻlash", "mehnat nizolari"],
        "intent": "procedural",
        "target_codes": ["Mehnat kodeksi"]
    },
    {
        "query": "dekretga chiqish tartibi",
        "q_terms": ["dekretga", "chiqish"],
        "formal_terms": ["homiladorlik", "tug'ruq", "ta'til", "bola parvarishi"],
        "intent": "procedural",
        "target_codes": ["Mehnat kodeksi"]
    },
    {
        "query": "bir oylik xabar bermay ishdan ketsa bo'ladimi",
        "q_terms": ["xabar", "bermay", "ishdan", "ketsa"],
        "formal_terms": ["mehnat shartnomasi", "ogohlantirish", "bekor qilish"],
        "intent": "factual",
        "target_codes": ["Mehnat kodeksi"]
    },
    {
        "query": "sinov muddatida ishchi huquqlari",
        "q_terms": ["sinov", "muddatida", "ishchi"],
        "formal_terms": ["sinov muddati", "mehnat shartnomasi", "xodim"],
        "intent": "factual",
        "target_codes": ["Mehnat kodeksi"]
    },
    {
        "query": "o'z ixtiyori bilan ishdan ketish",
        "q_terms": ["ixtiyori", "ishdan", "ketish"],
        "formal_terms": ["mehnat shartnomasi", "bekor qilish", "xodim tashabbusi"],
        "intent": "procedural",
        "target_codes": ["Mehnat kodeksi"]
    },

    # === 2. OILA SOHASIDA ===
    {
        "query": "ajrashganda bolalar kimga qoladi",
        "q_terms": ["ajrashganda", "bolalar", "kimga"],
        "formal_terms": ["nikohni bekor qilish", "farzand", "tarbiya", "vasiylik"],
        "intent": "factual",
        "target_codes": ["Oila kodeksi"]
    },
    {
        "query": "xotin nafaqa olishi mumkinmi",
        "q_terms": ["xotin", "nafaqa", "olishi"],
        "formal_terms": ["alimentlar", "moddiy ta'minlash", "turmush o'rtog'i"],
        "intent": "factual",
        "target_codes": ["Oila kodeksi"]
    },
    {
        "query": "ajrashish uchun kerakli hujjatlar",
        "q_terms": ["ajrashish", "kerakli", "hujjatlar"],
        "formal_terms": ["nikoh", "bekor qilish", "FHDYO", "ariza"],
        "intent": "procedural",
        "target_codes": ["Oila kodeksi"]
    },
    {
        "query": "er-xotin mol-mulkini bo'lish",
        "q_terms": ["er-xotin", "mol-mulkini", "bo'lish"],
        "formal_terms": ["umumiy mulk", "nikoh", "bo'lish", "ulush"],
        "intent": "procedural",
        "target_codes": ["Oila kodeksi"]
    },
    {
        "query": "bola asrash uchun nima kerak",
        "q_terms": ["bola", "asrash"],
        "formal_terms": ["farzandlikka olish", "vasiylik", "homiylik"],
        "intent": "procedural",
        "target_codes": ["Oila kodeksi"]
    },

    # === 3. JINOYAT SOHASIDA ===
    {
        "query": "o'g'irlik qilsa necha yil beradi",
        "q_terms": ["o'g'irlik", "necha", "yil"],
        "formal_terms": ["o'g'irlik", "ozodlikdan mahrum", "jazo"],
        "intent": "consequence",
        "target_codes": ["Jinoyat kodeksi"]
    },
    {
        "query": "urish-janjalda nima jazo bo'ladi",
        "q_terms": ["urish", "janjal", "jazo"],
        "formal_terms": ["tana shikastlash", "ozodlikdan mahrum", "jarima"],
        "intent": "consequence",
        "target_codes": ["Jinoyat kodeksi"]
    },
    {
        "query": "firibgarlik uchun javobgarlik",
        "q_terms": ["firibgarlik", "javobgarlik"],
        "formal_terms": ["firibgarlik", "jazo", "ozodlikdan mahrum"],
        "intent": "consequence",
        "target_codes": ["Jinoyat kodeksi"]
    },
    {
        "query": "pora berish va olish jazosi",
        "q_terms": ["pora", "berish", "olish"],
        "formal_terms": ["pora olish", "pora berish", "mansabdor shaxs", "jazo"],
        "intent": "consequence",
        "target_codes": ["Jinoyat kodeksi"]
    },
    {
        "query": "shartli jazo nima degani",
        "q_terms": ["shartli", "jazo"],
        "formal_terms": ["jazo tayinlash", "shartli", "ozodlikdan mahrum"],
        "intent": "factual",
        "target_codes": ["Jinoyat kodeksi"]
    },

    # === 4. UY-JOY SOHASIDA ===
    {
        "query": "kvartira sotib olish tartibi",
        "q_terms": ["kvartira", "sotib", "olish"],
        "formal_terms": ["turar joy", "oldi-sotdi", "mulk huquqi", "shartnoma"],
        "intent": "procedural",
        "target_codes": ["Uy-joy kodeksi"]
    },
    {
        "query": "uy ijarasini to'lamasam nima bo'ladi",
        "q_terms": ["ijarasini", "to'lamasam"],
        "formal_terms": ["ijara haqini", "toʻlash", "shartnomani bekor qilish"],
        "intent": "consequence",
        "target_codes": ["Uy-joy kodeksi"]
    },
    {
        "query": "yashash joyini ro'yxatga olish",
        "q_terms": ["yashash", "joyini", "ro'yxatga"],
        "formal_terms": ["turar joy", "davlat roʻyxatidan oʻtkazish", "mulk huquqi"],
        "intent": "procedural",
        "target_codes": ["Uy-joy kodeksi"]
    },
    {
        "query": "uydan haydash mumkinmi",
        "q_terms": ["uydan", "haydash"],
        "formal_terms": ["turar joydan", "koʻchirish", "ijaraga berish", "bekor qilish"],
        "intent": "factual",
        "target_codes": ["Uy-joy kodeksi"]
    },

    # === 5. FUQAROLIK SOHASIDA ===
    {
        "query": "qarz bermay qo'ysa sud qilish",
        "q_terms": ["qarz", "bermay", "sud"],
        "formal_terms": ["majburiyat", "qarz", "undiruv", "da'vo"],
        "intent": "procedural",
        "target_codes": ["Fuqarolik kodeksi"]
    },
    {
        "query": "meros bo'lish tartibi",
        "q_terms": ["meros", "bo'lish"],
        "formal_terms": ["meros", "merosxo'r", "vasiyatnoma", "qonun bo'yicha"],
        "intent": "procedural",
        "target_codes": ["Fuqarolik kodeksi"]
    },
    {
        "query": "shartnomani buzish oqibatlari",
        "q_terms": ["shartnomani", "buzish", "oqibatlari"],
        "formal_terms": ["shartnoma", "bekor qilish", "zarar", "kompensatsiya"],
        "intent": "consequence",
        "target_codes": ["Fuqarolik kodeksi"]
    },
    {
        "query": "da'vo arizasi muddati o'tib ketsa",
        "q_terms": ["da'vo", "muddati", "o'tib"],
        "formal_terms": ["da'vo muddati", "muddatni tiklash"],
        "intent": "temporal",
        "target_codes": ["Fuqarolik kodeksi"]
    },

    # === 6. MA'MURIY SOHASIDA ===
    {
        "query": "yo'l qoidasini buzganlik jarimalari",
        "q_terms": ["yo'l", "qoidasini", "buzganlik"],
        "formal_terms": ["transport", "qoidalar", "jarima", "maʼmuriy javobgarlik"],
        "intent": "consequence",
        "target_codes": ["Mamuriy javobgarlik kodeksi"]
    },
    {
        "query": "ichkilik ichib mashinaga o'tirsa",
        "q_terms": ["ichkilik", "ichib", "mashinaga"],
        "formal_terms": ["mast holda", "transport", "boshqarish", "jazo"],
        "intent": "consequence",
        "target_codes": ["Mamuriy javobgarlik kodeksi"]
    },
    {
        "query": "mayda bezorilik jazosi",
        "q_terms": ["mayda", "bezorilik"],
        "formal_terms": ["mayda bezorilik", "maʼmuriy jazo", "qamoq"],
        "intent": "consequence",
        "target_codes": ["Mamuriy javobgarlik kodeksi"]
    },

    # === 7. KODEKSLARARO ===
    {
        "query": "voyaga yetmagan bolaning javobgarligi",
        "q_terms": ["voyaga", "yetmagan", "javobgarligi"],
        "formal_terms": ["voyaga yetmagan", "javobgarlik", "jazo"],
        "intent": "factual",
        "target_codes": ["Jinoyat kodeksi", "Mamuriy javobgarlik kodeksi"]
    },
    {
        "query": "ayollar uchun qanday imtiyozlar bor",
        "q_terms": ["ayollar", "imtiyozlar"],
        "formal_terms": ["ayollar", "homilador", "kafolat", "imtiyoz"],
        "intent": "factual",
        "target_codes": ["Mehnat kodeksi", "Oila kodeksi"]
    },
    {
        "query": "mulk huquqini himoya qilish",
        "q_terms": ["mulk", "himoya"],
        "formal_terms": ["mulk huquqi", "himoya", "buzilish", "da'vo"],
        "intent": "procedural",
        "target_codes": ["Fuqarolik kodeksi", "Uy-joy kodeksi"]
    },
]


def create_hard_queries(chunks):
    """
    Qiyin so'rovlarni yaratish — relevance hisoblash
    
    Relevance mantiq:
    - formal_terms dan 2+ tasi bo'lsa → rel=2 (to'liq mos)
    - formal_terms dan 1 tasi bo'lsa + to'g'ri kodeks → rel=1 (qisman mos)
    """
    queries = []
    
    for sq in HARD_QUERIES:
        rel = {}
        for i, c in enumerate(chunks):
            cl = c["text"].lower()
            
            # formal_terms bo'yicha moslik
            formal_matches = sum(1 for ft in sq["formal_terms"] if ft.lower() in cl)
            
            # Kodeks mosligi
            code_match = any(tc.lower() in c["code"].lower() for tc in sq["target_codes"])
            
            if formal_matches >= 2 and code_match:
                rel[i] = 2
            elif formal_matches >= 1 and code_match:
                rel[i] = 1
            elif formal_matches >= 2:
                rel[i] = 1  # to'g'ri terminlar, lekin boshqa kodeksda
        
        if rel:
            queries.append((sq["query"], sq["q_terms"], rel, sq["intent"]))
    
    print("  %d ta qiyin so'rov yaratildi" % len(queries))
    
    # Intent bo'yicha taqsimot
    intents = {}
    for _, _, _, intent in queries:
        intents[intent] = intents.get(intent, 0) + 1
    for intent, count in sorted(intents.items()):
        print("    %s: %d" % (intent, count))
    
    return queries


# Test
if __name__ == "__main__":
    print("Jami: %d ta qiyin so'rov" % len(HARD_QUERIES))
    for sq in HARD_QUERIES:
        print("  [%s] %s" % (sq["intent"], sq["query"]))
        print("    BM25 terminlari: %s" % sq["q_terms"])
        print("    Rasmiy terminlar: %s" % sq["formal_terms"])
        print()