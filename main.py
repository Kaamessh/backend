import os
import json
import logging
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import requests
from langdetect import detect, DetectorFactory
import numpy as np
import google.generativeai as genai
from dotenv import load_dotenv
from bs4 import BeautifulSoup

# Ensure consistent language detection
DetectorFactory.seed = 0

# Load environment variables
load_dotenv()

SERPER_API_KEY = os.getenv("SERPER_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not SERPER_API_KEY:
    logging.warning("SERPER_API_KEY is not set.")
if not GEMINI_API_KEY:
    logging.warning("GEMINI_API_KEY is not set.")
else:
    genai.configure(api_key=GEMINI_API_KEY)

app = FastAPI(title="Lookit Copyright Verification Microservice")

class ArticleRequest(BaseModel):
    title: str
    content: str

def get_first_sentence(text: str) -> str:
    # A simple heuristic for first sentence extraction. 
    # Can be improved using NLTK or spacy for production.
    sentences = text.replace('?', '.').replace('!', '.').split('.')
    if sentences:
        return sentences[0].strip()
    return text.strip()

def scrape_article_text(url: str) -> str:
    try:
        response = requests.get(url, timeout=5)
        soup = BeautifulSoup(response.content, 'html.parser')
        paragraphs = soup.find_all('p')
        text = ' '.join([p.get_text() for p in paragraphs])
        return text
    except Exception as e:
        logging.error(f"Scraping error for {url}: {e}")
        return ""

def search_serper(query: str, lang: str) -> dict:
    url = "https://google.serper.dev/search"
    
    # Map langdetect output to Serper parameters
    # Serper hl: language, gl: country
    hl = "en"
    gl = "us"
    if lang == "ta":
        hl = "ta"
        gl = "in"

    payload = json.dumps({
        "q": query,
        "hl": hl,
        "gl": gl
    })
    headers = {
        'X-API-KEY': SERPER_API_KEY,
        'Content-Type': 'application/json'
    }
    
    response = requests.request("POST", url, headers=headers, data=payload)
    print(f"Serper API response status: {response.json()}")
    if response.status_code == 200:
        return response.json()
    else:
        logging.error(f"Serper API error: {response.text}")
        return {}

def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return dot_product / (norm_v1 * norm_v2)

def get_embedding(text: str):
    try:
        result = genai.embed_content(
            model="models/gemini-embedding-2",
            content=text,
            task_type="retrieval_document"
        )
        return result['embedding']
    except Exception as e:
        logging.error(f"Gemini API error: {e}")
        return None

@app.post("/verify_article")
async def verify_article(request: ArticleRequest):
    if not request.content or not request.title:
        raise HTTPException(status_code=400, detail="Title and content are required.")

    # Language Detection
    try:
        lang = detect(request.content)
    except Exception as e:
        lang = "en"  # default to English if detection fails

    # Phase 1: Exact Match
    first_sentence = get_first_sentence(request.content)
    if first_sentence:
        exact_query = f'"{first_sentence}"'
        search_results = search_serper(exact_query, lang)
        
        organic_results = search_results.get("organic", [])
        if organic_results:
            source_url = organic_results[0].get("link", "Unknown URL")
            return {
                "status": "REJECTED",
                "reason": "Exact match found for the first sentence.",
                "source_url": source_url
            }

    # Phase 2: Semantic Match
    search_results = search_serper(request.title, lang)
    organic_results = search_results.get("organic", [])
    
    if not organic_results:
        return {"status": "APPROVED", "reason": "No similar articles found."}
    
    # Fetch the full text of the top 3 results
    top_urls = [result.get("link") for result in organic_results[:3] if result.get("link")]
    scraped_texts = [scrape_article_text(url) for url in top_urls]
    combined_snippets = " ".join(scraped_texts)
    
    # Truncate to avoid exceeding embedding token limits
    combined_snippets = combined_snippets[:20000]
    
    if not combined_snippets.strip():
         return {"status": "APPROVED", "reason": "No informative content found on similar articles for semantic comparison."}

    user_content_embedding = get_embedding(request.content)
    snippets_embedding = get_embedding(combined_snippets)
    
    if user_content_embedding is None or snippets_embedding is None:
         return {"status": "APPROVED", "reason": "Semantic comparison failed due to API limits or errors."}
         
    similarity_score = cosine_similarity(user_content_embedding, snippets_embedding)
    
    if similarity_score > 0.85:
        return {
            "status": "FLAGGED_FOR_MANUAL_REVIEW",
            "reason": f"Semantic similarity score ({similarity_score:.2f}) exceeds threshold (0.85).",
            "score": float(similarity_score),
            "sources": top_urls
        }
    else:
        return {
            "status": "APPROVED",
            "reason": f"Semantic similarity score ({similarity_score:.2f}) is below threshold.",
            "score": float(similarity_score),
            "sources": top_urls
        }

@app.get("/", response_class=HTMLResponse)
async def read_root():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Lookit - Copyright Verification</title>
        <style>
            :root {
                --primary: #4F46E5;
                --primary-hover: #4338CA;
                --bg: #0F172A;
                --surface: #1E293B;
                --text: #F8FAFC;
                --text-muted: #94A3B8;
                --border: #334155;
            }
            body {
                font-family: 'Inter', system-ui, -apple-system, sans-serif;
                background-color: var(--bg);
                color: var(--text);
                margin: 0;
                padding: 2rem;
                display: flex;
                justify-content: center;
                align-items: center;
                min-height: 100vh;
            }
            .container {
                background: var(--surface);
                padding: 2.5rem;
                border-radius: 1rem;
                box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.5), 0 8px 10px -6px rgba(0, 0, 0, 0.5);
                width: 100%;
                max-width: 600px;
                border: 1px solid var(--border);
            }
            h1 {
                margin-top: 0;
                font-size: 1.875rem;
                font-weight: 700;
                margin-bottom: 0.5rem;
                background: linear-gradient(to right, #818CF8, #C084FC);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            p {
                color: var(--text-muted);
                margin-bottom: 2rem;
            }
            .form-group {
                margin-bottom: 1.5rem;
            }
            label {
                display: block;
                margin-bottom: 0.5rem;
                font-weight: 500;
                font-size: 0.875rem;
            }
            input[type="text"], textarea {
                width: 100%;
                padding: 0.75rem;
                border-radius: 0.5rem;
                border: 1px solid var(--border);
                background: var(--bg);
                color: var(--text);
                font-family: inherit;
                box-sizing: border-box;
                transition: border-color 0.2s;
            }
            input[type="text"]:focus, textarea:focus {
                outline: none;
                border-color: var(--primary);
                box-shadow: 0 0 0 2px rgba(79, 70, 229, 0.2);
            }
            button {
                background-color: var(--primary);
                color: white;
                border: none;
                padding: 0.75rem 1.5rem;
                border-radius: 0.5rem;
                font-weight: 600;
                cursor: pointer;
                width: 100%;
                transition: background-color 0.2s, transform 0.1s;
            }
            button:hover {
                background-color: var(--primary-hover);
            }
            button:active {
                transform: scale(0.98);
            }
            #result {
                margin-top: 1.5rem;
                padding: 1rem;
                border-radius: 0.5rem;
                background: var(--bg);
                border: 1px solid var(--border);
                white-space: pre-wrap;
                font-family: 'JetBrains Mono', monospace;
                font-size: 0.875rem;
                display: none;
                overflow-x: auto;
            }
            .status-rejected { border-left: 4px solid #EF4444; }
            .status-flagged { border-left: 4px solid #F59E0B; }
            .status-approved { border-left: 4px solid #10B981; }
            .loader {
                border: 3px solid rgba(255,255,255,0.1);
                border-radius: 50%;
                border-top: 3px solid white;
                width: 20px;
                height: 20px;
                animation: spin 1s linear infinite;
                display: inline-block;
                vertical-align: middle;
                margin-right: 8px;
                display: none;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Lookit Verification</h1>
            <p>Copyright Verification Microservice</p>
            
            <div class="form-group">
                <label for="title">Article Title</label>
                <input type="text" id="title" placeholder="Enter article title...">
            </div>
            
            <div class="form-group">
                <label for="content">Article Content</label>
                <textarea id="content" rows="6" placeholder="Enter article content..."></textarea>
            </div>
            
            <button id="verifyBtn" onclick="verify()">
                <div class="loader" id="loader"></div>
                <span id="btnText">Verify Article</span>
            </button>
            
            <pre id="result"></pre>
        </div>

        <script>
            async function verify() {
                const title = document.getElementById('title').value;
                const content = document.getElementById('content').value;
                const resultDiv = document.getElementById('result');
                const btn = document.getElementById('verifyBtn');
                const loader = document.getElementById('loader');
                const btnText = document.getElementById('btnText');
                
                if (!title || !content) {
                    alert('Please provide both title and content.');
                    return;
                }

                // UI loading state
                btn.disabled = true;
                loader.style.display = 'inline-block';
                btnText.innerText = 'Verifying...';
                resultDiv.style.display = 'none';
                resultDiv.className = '';

                try {
                    const response = await fetch('/verify_article', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({ title, content })
                    });
                    
                    const data = await response.json();
                    
                    resultDiv.style.display = 'block';
                    resultDiv.textContent = JSON.stringify(data, null, 2);
                    
                    if (data.status === 'REJECTED') {
                        resultDiv.classList.add('status-rejected');
                    } else if (data.status === 'FLAGGED_FOR_MANUAL_REVIEW') {
                        resultDiv.classList.add('status-flagged');
                    } else if (data.status === 'APPROVED') {
                        resultDiv.classList.add('status-approved');
                    }

                } catch (error) {
                    resultDiv.style.display = 'block';
                    resultDiv.textContent = 'Error: ' + error.message;
                    resultDiv.classList.add('status-rejected');
                } finally {
                    btn.disabled = false;
                    loader.style.display = 'none';
                    btnText.innerText = 'Verify Article';
                }
            }
        </script>
    </body>
    </html>
    """

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
