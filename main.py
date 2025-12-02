import os
import sys
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

# Add app directory to path for imports
APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)

from rag_chain import build_qa_agent

app = FastAPI()

# Get the directory where this file is located (already set above)
templates = Jinja2Templates(directory=os.path.join(APP_DIR, "templates"))
if os.path.exists(os.path.join(APP_DIR, "static")):
    app.mount("/static", StaticFiles(directory=os.path.join(APP_DIR, "static")), name="static")

# Simple in-memory session memory
user_sessions = {}

def get_session_id(request: Request) -> str:
    # Uses IP for demo, use secure system for real prod use!
    return request.client.host

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    session_id = get_session_id(request)
    conversation = user_sessions.get(session_id, [])
    return templates.TemplateResponse("index.html", {
        "request": request,
        "conversation": conversation
    })

@app.post("/ask", response_class=HTMLResponse)
async def ask_question(request: Request, user_query: str = Form(...)):
    from langchain_core.messages import HumanMessage
    
    session_id = get_session_id(request)
    conversation = user_sessions.get(session_id, [])
    
    print(f"\n{'='*60}")
    print(f"Processing query: {user_query}")
    print(f"Session ID: {session_id}")
    print(f"{'='*60}")
    
    try:
        # Create a fresh agent for each request to avoid state persistence issues
        qa_agent = build_qa_agent()
        print(f"[DEBUG] Fresh agent created")
        
        # Invoke the agent with LangGraph message format
        result = qa_agent.invoke({"messages": [HumanMessage(content=user_query)]})
        print(f"[DEBUG] Agent invoked successfully")
        print(f"[DEBUG] Result keys: {result.keys()}")
        print(f"[DEBUG] Number of messages: {len(result.get('messages', []))}")
        
        # Extract the final message from agent output
        if isinstance(result, dict) and "messages" in result:
            final_msg = result["messages"][-1]
            print(f"[DEBUG] Final message type: {type(final_msg)}")
            answer = final_msg.content if hasattr(final_msg, 'content') else str(final_msg)
            print(f"[DEBUG] Answer (first 200 chars): {answer[:200]}")
        else:
            answer = "No response generated"
            
    except Exception as e:
        print(f"Error invoking agent: {e}")
        import traceback
        traceback.print_exc()
        answer = f"Error: {str(e)}"
    
    conversation.append({"question": user_query, "answer": answer})
    user_sessions[session_id] = conversation
    return templates.TemplateResponse("index.html", {
        "request": request,
        "conversation": conversation
    })

@app.get("/reset")
async def reset(request: Request):
    session_id = get_session_id(request)
    user_sessions[session_id] = []
    return RedirectResponse("/", status_code=302)