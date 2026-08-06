import os
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client, Client
import bcrypt  # <--- WE ARE NOW USING BCRYPT DIRECTLY

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()

# Verify essential environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123") # Default admin password

if not all([OPENAI_API_KEY, SUPABASE_URL, SUPABASE_SERVICE_KEY]):
    raise ValueError("Missing required environment variables. Please check your .env file.")

app = FastAPI(title="Company AI Portal Backend", version="1.1.0")

# Add CORS to allow the Frontend to communicate with the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OpenAI and Supabase clients
openai_client = OpenAI(api_key=OPENAI_API_KEY)
supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

# --- Pydantic Models ---
class DocumentInput(BaseModel):
    content: str
    metadata: dict = {}

class QueryInput(BaseModel):
    question: str
    user_position: str = "Admin" 

class LoginRequest(BaseModel):
    username: str
    password: str
    is_admin: bool

class UserCreate(BaseModel):
    name: str
    username: str
    password: str
    position: str

# --- Endpoints ---

@app.get("/")
def health_check():
    """Health check endpoint to verify the API is running."""
    return {"status": "healthy", "message": "Backend is up and running successfully!"}

@app.post("/login")
def login(req: LoginRequest):
    if req.is_admin:
        if req.password == ADMIN_PASSWORD:
            return {"status": "success", "role": "Admin", "position": "Admin", "name": "Administrator"}
        raise HTTPException(status_code=401, detail="Invalid Admin Password")
    else:
        # Search for the employee in the database
        res = supabase.table("app_users").select("*").eq("username", req.username).execute()
        if not res.data:
            raise HTTPException(status_code=401, detail="User not found")
        
        user = res.data[0]
        
        # Verify password using bcrypt directly
        try:
            is_valid = bcrypt.checkpw(
                req.password.encode('utf-8'), 
                user["password_hash"].encode('utf-8')
            )
        except Exception as e:
            logger.error(f"Password verification error: {e}")
            raise HTTPException(status_code=401, detail="Invalid Password format in DB")

        if not is_valid:
            raise HTTPException(status_code=401, detail="Invalid Password")
            
        return {"status": "success", "role": "Employee", "position": user["position"], "name": user["name"]}

@app.post("/admin/users")
def create_user(user: UserCreate):
    try:
        # Hash the password directly using bcrypt (bypassing passlib bug)
        salt = bcrypt.gensalt()
        hashed_password_bytes = bcrypt.hashpw(user.password.encode('utf-8'), salt)
        hashed_password_string = hashed_password_bytes.decode('utf-8')
        
        data = {
            "name": user.name,
            "username": user.username,
            "password_hash": hashed_password_string,
            "position": user.position
        }
        supabase.table("app_users").insert(data).execute()
        return {"status": "success", "message": "Employee created successfully"}
    except Exception as e:
        logger.error(f"Error creating user: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Error creating user: {str(e)}")

@app.get("/admin/users")
def get_users():
    res = supabase.table("app_users").select("id, name, username, position").execute()
    return res.data

@app.delete("/admin/users/{user_id}")
def delete_user(user_id: str):
    supabase.table("app_users").delete().eq("id", user_id).execute()
    return {"status": "success", "message": "User deleted"}

@app.post("/add-document")
def add_document(doc: DocumentInput):
    try:
        response = openai_client.embeddings.create(
            input=doc.content,
            model="text-embedding-3-small"
        )
        vector = response.data[0].embedding

        data = {
            "content": doc.content,
            "metadata": doc.metadata, 
            "embedding": vector
        }
        
        supabase.table("documents").insert(data).execute()
        return {"status": "success", "message": "Document added successfully."}
    except Exception as e:
        logger.error(f"Error adding document: {str(e)}")
        raise HTTPException(status_code=500, detail="Error adding document.")

@app.post("/ask")
def ask_question(query: QueryInput):
    try:
        response = openai_client.embeddings.create(
            input=query.question,
            model="text-embedding-3-small"
        )
        query_vector = response.data[0].embedding

        # Pass user_position to Supabase RPC function
        match_response = supabase.rpc(
            "match_documents",
            {
                "query_embedding": query_vector,
                "match_threshold": 0.3,
                "match_count": 3,
                "user_position": query.user_position
            }
        ).execute()

        matched_docs = match_response.data
        context_text = "\n\n---\n\n".join([doc["content"] for doc in matched_docs]) if matched_docs else "No relevant company policies found."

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

        return {
            "question": query.question,
            "answer": chat_response.choices[0].message.content,
            "sources": [doc["metadata"] for doc in matched_docs]
        }
    except Exception as e:
        logger.error(f"Error processing question: {str(e)}")
        # التعديل هنا: إرجاع الخطأ الفعلي للواجهة الأمامية بدلاً من رسالة عامة
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")