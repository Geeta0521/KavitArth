import os
os.makedirs("poems_kb", exist_ok=True)

poem1 = """POET: कुसुमाग्रज (वि. वा. शिरवाडकर)
ERA: 20th century, Modern Marathi literature
LANGUAGE_STYLE: आधुनिक मराठी, सोपी भाषा

POEM_TEXT:
ऐकू येते का तुम्हाला
धरतीच्या हुंदक्याची भाषा?
प्रत्येक कणात आहे दडलेली
एक अपुरी आशा.

शेतकऱ्याच्या घामाचे मोल
कधी कळेल का जगाला?
माती माती म्हणता माती
जीव लावतो मातीला.

DETAILED_MEANING_MARATHI:
या कवितेत कुसुमाग्रजांनी शेतकऱ्याच्या जीवनाचे वर्णन केले आहे. प्रत्येक कणात शेतकऱ्याचे स्वप्न, कष्ट आणि आशा दडलेली आहे.
धरतीच्या हुंदक्याची भाषा म्हणजे जमीन जणू रडत आहे, तिची व्यथा कोणाला समजत नाही.
माती माती म्हणता माती, जीव लावतो मातीला — शेतकऱ्यासाठी माती म्हणजे त्याचे सर्वस्व आहे.

CULTURAL_CONTEXT:
कुसुमाग्रज हे मराठीतील सर्वश्रेष्ठ कवींपैकी एक. त्यांना महाराष्ट्राचे शेक्सपिअर असेही म्हणतात.

KEYWORDS: शेतकरी, माती, कष्ट, आशा, समाज, धरती"""

poem2 = """POET: संत नामदेव
ERA: 13th-14th century, Varkari Sant tradition
LANGUAGE_STYLE: जुनी मराठी, अभंग शैली

POEM_TEXT:
विठ्ठल विठ्ठल गजर करा
पांडुरंगाचा जयजयकार करा
उभा असे भीवरेच्या तीरी
कटेवरी ठेवूनिया कर

चंद्रभागेच्या वाळवंटात
नाचती वारकरी दंगत
नामा म्हणे माझा विठ्ठल
भक्तांचा तो कैवारी

DETAILED_MEANING_MARATHI:
विठ्ठल विठ्ठल गजर करा म्हणजे विठ्ठलाचे नाव मोठ्याने आनंदाने घ्या.
विठ्ठल भीमा नदीच्या काठावर कमरेवर हात ठेवून उभा आहे — ही पंढरपूरमधील प्रसिद्ध मूर्ती आहे.
चंद्रभागा नदीच्या वाळवंटात वारकरी आनंदाने नाचत आहेत.
नामदेव म्हणतात माझा विठ्ठल भक्तांचा रक्षणकर्ता आहे.

CULTURAL_CONTEXT:
संत नामदेव 13व्या शतकातील वारकरी संत होते. शीख धर्माच्या गुरु ग्रंथ साहिबमध्ये नामदेवांचे अभंग समाविष्ट आहेत.

KEYWORDS: विठ्ठल, पांडुरंग, वारकरी, अभंग, पंढरपूर, भक्ती"""

poem3 = """POET: गुरू ठाकूर
ERA: Contemporary Modern Marathi
LANGUAGE_STYLE: आधुनिक मराठी, प्रेरणादायी

POEM_TEXT:
असे जगावे छाताडावर आव्हानाचे लावून अत्तर
नजर रोखूनी नजरेमध्ये आयुष्याला द्यावे उत्तर

नको गुलामी नक्षत्रांची भीती आंधळी ताऱ्यांची
आयुष्याला भिडतानाही चैन करावी स्वप्नांची

असे दांडगी ईछा ज्याची मार्ग तयाला मिळती सत्तर
नजर रोखूनी नजरे मध्ये आयुष्याला द्यावे उत्तर

DETAILED_MEANING_MARATHI:
आयुष्यातील संकटांना घाबरू नये. आव्हानांना अत्तर समजून सामोरे जावे.
आयुष्याकडे बघण्याचा दृष्टिकोन सकारात्मक असावा.
ज्याची इच्छाशक्ती दांडगी असते त्याला अनेक मार्ग मिळतात.

CULTURAL_CONTEXT:
गुरू ठाकूर हे आधुनिक मराठी कवी आहेत. त्यांच्या कविता तरुणाईला प्रेरणा देतात.

KEYWORDS: आव्हान, जीवन, प्रेरणा, स्वप्न, इच्छाशक्ती, उत्तर"""

for i, poem in enumerate([poem1, poem2, poem3], 1):
    with open(f"poems_kb/0{i}_poem.txt", "w", encoding="utf-8") as f:
        f.write(poem)

print("✅ All poems saved!")


# ═══════════════════════════════════════════
 #Load RAG pipeline
# ═══════════════════════════════════════════

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import google.generativeai as genai

GEMINI_API_KEY = "your_gemini_api_key_here"  # paste your key from aistudio.google.com
genai.configure(api_key=GEMINI_API_KEY)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
all_texts = []

for filename in os.listdir("poems_kb"):
    if filename.endswith(".txt"):
        with open(f"poems_kb/{filename}", "r", encoding="utf-8") as f:
            content = f.read()
        splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
        all_texts.extend(splitter.split_text(content))

vectorstore = FAISS.from_texts(all_texts, embeddings)
print(f"✅ Loaded {len(all_texts)} chunks!")


# ═══════════════════════════════════════════
Explain any poem
# ═══════════════════════════════════════════

import time

def explain(poem):
    results = vectorstore.similarity_search(poem, k=4)
    context = "\n\n".join([d.page_content for d in results])

    prompt = f"""तुम्ही मराठी साहित्य तज्ञ आहात.
फक्त खालील कवितेचा अर्थ सांगा. संदर्भ माहिती फक्त पार्श्वभूमीसाठी वापरा.
इतर कोणत्याही कवितेबद्दल बोलू नका.

संदर्भ (पार्श्वभूमी):
{context}

फक्त या कवितेचा अर्थ सांगा:
{poem}

१. सोप्या मराठीत फक्त वरील कवितेचा अर्थ सांगा.
२. फक्त वरील कवितेचे English translation द्या."""

    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        if "429" in str(e):
            print("Rate limit — waiting 60 seconds...")
            time.sleep(60)
            model = genai.GenerativeModel("gemini-2.5-flash")
            return model.generate_content(prompt).text
        else:
            return f"Error: {e}"


# ── Paste any Marathi poem here and run ──
poem = """ऐकू येते का तुम्हाला
धरतीच्या हुंदक्याची भाषा?
प्रत्येक कणात आहे दडलेली
एक अपुरी आशा."""

print(explain(poem))
