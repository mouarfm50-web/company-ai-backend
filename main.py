import os
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client, Client

# إعداد تسجيل الأخطاء (Logging)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()

# التحقق من وجود متغيرات البيئة الأساسية
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")

if not all([OPENAI_API_KEY, SUPABASE_URL, SUPABASE_SERVICE_KEY]):
    raise ValueError("Missing required environment variables. Please check your .env file.")

app = FastAPI(title="Company AI Portal Backend", version="1.0.0")

# إضافة CORS للسماح للـ Frontend بالاتصال بالـ API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # في بيئة الإنتاج، ضع رابط الـ Frontend الخاص بك بدلاً من "*"
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OpenAI and Supabase clients
openai_client = OpenAI(api_key=OPENAI_API_KEY)
supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

# Define request body models using Pydantic
class DocumentInput(BaseModel):
    content: str
    metadata: dict = {}

class QueryInput(BaseModel):
    question: str


@app.get("/")
def health_check():
    """Health check endpoint to verify the API is running."""
    return {"status": "healthy", "message": "Backend is up and running successfully!"}


@app.post("/add-document")
def add_document(doc: DocumentInput):
    """Embed text content using OpenAI and store it inside Supabase vector database."""
    try:
        # 1. Generate vector embedding
        response = openai_client.embeddings.create(
            input=doc.content,
            model="text-embedding-3-small"
        )
        vector = response.data[0].embedding

        # 2. Insert content, metadata, and vector into Supabase
        data = {
            "content": doc.content,
            "metadata": doc.metadata,
            "embedding": vector
        }
        
        db_response = supabase.table("documents").insert(data).execute()
        return {"status": "success", "message": "Document added and vectorized successfully."}
        
    except Exception as e:
        logger.error(f"Error adding document: {str(e)}")
        raise HTTPException(status_code=500, detail="An error occurred while adding the document.")


@app.post("/ask")
def ask_question(query: QueryInput):
    """Search for relevant company documents using vector similarity and generate an AI answer."""
    try:
        # 1. Embed the user's question
        response = openai_client.embeddings.create(
            input=query.question,
            model="text-embedding-3-small"
        )
        query_vector = response.data[0].embedding

        # 2. Perform similarity search using Supabase RPC
        match_response = supabase.rpc(
            "match_documents",
            {
                "query_embedding": query_vector,
                "match_threshold": 0.3, # يمكنك تعديل هذه النسبة حسب دقة البحث المطلوبة
                "match_count": 3
            }
        ).execute()

        matched_docs = match_response.data

        # 3. Combine retrieved context chunks
        context_text = "\n\n---\n\n".join([doc["content"] for doc in matched_docs]) if matched_docs else "No relevant company policies found."

        # 4. Generate the final answer using OpenAI Chat Completion
        system_prompt = (
            "You are an internal corporate AI assistant. Use the provided company documents context "
            "to answer the employee's question accurately and professionally. "
            "If the answer cannot be found in the context, state clearly that you don't know based on company policies.\n\n"
            f"Context:\n{context_text}"
        )

        chat_response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query.question}
            ],
            temperature=0.2
        )

        answer = chat_response.choices[0].message.content

        return {
            "question": query.question,
            "answer": answer,
            "sources": [doc["metadata"] for doc in matched_docs] # إرجاع الـ metadata فقط كمصادر أفضل من إرجاع النص كاملاً
        }

    except Exception as e:
        logger.error(f"Error processing question: {str(e)}")
        raise HTTPException(status_code=500, detail="An error occurred while processing your question.")