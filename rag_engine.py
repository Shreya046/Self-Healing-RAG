import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

print(" Starting Chapter 1: Building the Core RAG Engine...")

# 1. Load the PDF (CS Lead Task)
pdf_path = "data/IWMSC Module-3.pdf"
print(f" Loading PDF from: {pdf_path}")

loader = PyPDFLoader(pdf_path)
docs = loader.load()
print(f"✅ Successfully loaded {len(docs)} pages from the PDF.")

# 2. Chunk the Text (CS Lead Task)
print(" Splitting document into manageable chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(docs)
print(f"✅ Created {len(chunks)} total text chunks.")

# 3. Create Vector Store (AI & CS Lead Collaborative Task)
print(" Initializing local HuggingFace embedding model (this may take a moment on first run)...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print(" Saving chunks into ChromaDB vector database...")
vector_store = Chroma.from_documents(chunks, embeddings)
print("✅ Vector store successfully created and populated!")

# 4. Create the Retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
print(" Retriever is active and ready to search.")

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 5. Initialize the Gemini LLM
# Replace the string below with your actual Gemini API key from Google AI Studio
os.environ["GOOGLE_API_KEY"] = "PASTE_YOUR_GEMINI_API_KEY_HERE"

print(" Initializing Gemini LLM...")
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0)

# 6. Define the Prompt Template (AI Lead Task)
print(" Setting up prompt templates...")
prompt_template = ChatPromptTemplate.from_template(
    """You are a helpful assistant. Answer the question based ONLY on the provided context. 
If the context doesn't contain the answer, say "I don't know".

Context:
{context}

Question: {question}
Answer:"""
)

# 7. Stitch the Generation Chain together
chain = prompt_template | llm | StrOutputParser()

# 8. Test Your RAG System!
# Adjust this question based on what you know is inside your IWMSC Module-3 PDF
test_question = "What is the main topic discussed in this module?" 

print(f"\n Searching PDF for context related to: '{test_question}'...")
retrieved_docs = retriever.invoke(test_question)

# Format the documents into a single text block
context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])

print(" Sending context and question to Gemini...")
answer = chain.invoke({"context": context_text, "question": test_question})

print("\n === LLM RESPONSE ===")
print(answer)
print("========================")

from pydantic import BaseModel, Field

# 1. Define the Structured Output Schema for the Critic
class GradeAnswer(BaseModel):
    """Binary score for checking if a generated answer is grounded in the retrieved context."""
    binary_score: str = Field(
        description="Answer is grounded in the context, 'yes' or 'no'"
    )

# 2. Configure the Critic LLM (AI Lead Task)
print("\n Configuring Critic Agent...")
# Bind the structured output schema so the LLM outputs exact JSON matching our GradeAnswer class
critic_llm = llm.with_structured_output(GradeAnswer)

# 3. Create the Critic Prompt
critic_prompt = ChatPromptTemplate.from_template(
    """You are a strict grader evaluating whether an LLM answer is fully grounded in and supported by a set of retrieved facts.
    
Fact Chunks:
{context}

Generated Answer to Evaluate:
{generation}

Provide a binary score of 'yes' or 'no'. 
Select 'yes' if the answer is entirely supported by the facts. 
Select 'no' if the answer contains any outside information, contradictions, or unverified claims not explicitly mentioned in the facts."""
)

# 4. Stitch the Critic Chain
critic_chain = critic_prompt | critic_llm

import time # Ensure this is imported at the top

# 5. Test the Critic Node (Collaborative Test)
print(" Waiting a few seconds to refresh API limits...")
time.sleep(5) # Gives the API a moment to rest

print(" Critic is analyzing the generated response...")
grade = critic_chain.invoke({"context": context_text, "generation": answer})

print(f"\n === CRITIC EVALUATION ===")
print(f"Is the answer grounded? -> {grade.binary_score.upper()}")
print("==============================")

from typing import Dict, List, TypedDict
from langgraph.graph import END, StateGraph

# 1. Define the Shared State (Collaborative Task)
class GraphState(TypedDict):
    question: str
    context: str
    generation: str
    loop_count: int

# 2. Define Node Functions (CS Lead Architecture Layout)
def retrieve_node(state: GraphState) -> Dict:
    print("---  NODE: RETRIEVING DOCUMENTS ---")
    question = state["question"]
    retrieved_docs = retriever.invoke(question)
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    return {"context": context_text}

def generate_node(state: GraphState) -> Dict:
    print("---  NODE: GENERATING ANSWER ---")
    context = state["context"]
    question = state["question"]
    
    # Run our answer generation chain
    answer = chain.invoke({"context": context, "question": question})
    return {"generation": answer}

def critic_node(state: GraphState) -> Dict:
    print("---  NODE: EVALUATING GROUNDING ---")
    
    # Add this line to give the free-tier API a breather between rapid loops
    print(" Giving the API a 4-second breather...")
    time.sleep(4) 
    
    context = state["context"]
    generation = state["generation"]
    
    # Run the critic evaluation chain
    grade = critic_chain.invoke({"context": context, "generation": generation})
    
    if "don't know" in generation.lower() or grade.binary_score.lower() == "no":
        print(" Critic Warning: Answer is unsupported or missing explicit context details.")
        return {"loop_count": state.get("loop_count", 0) + 1}
    
    print("✨ Critic Success: Answer verified as grounded!")
    return {"loop_count": state.get("loop_count", 0)}

# 3. Define the Router Decision Logic (CS Lead Task)
def decide_next_step(state: GraphState) -> str:
    print("---  ROUTER: DECIDING ROUTE ---")
    generation = state["generation"]
    loop_count = state.get("loop_count", 0)
    
    # Self-healing rule logic
    if "don't know" not in generation.lower():
        print("➡️ Route: Perfect Answer found. Ending workflow.")
        return "end"
    
    if loop_count >= 2:
        print("➡️ Route: Max retries exceeded. Exiting gracefully.")
        return "end"
    
    print(f"🔄 Route: Self-Healing Triggered (Attempt {loop_count}). Re-retrieving...")
    return "retrieve"

# 4. Construct the Graph (Collaborative Task)
workflow = StateGraph(GraphState)

# Add our workflow building blocks
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)
workflow.add_node("critic", critic_node)

# Set the linear execution pipeline flow
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "critic")

# Add the conditional breakout choice logic path
workflow.add_conditional_edges(
    "critic",
    decide_next_step,
    {
        "retrieve": "retrieve",
        "end": END
    }
)


app = workflow.compile()
print(" LangGraph workflow successfully compiled!")


print("\n RUNNING SYSTEM TEST...")
initial_inputs = {
    "question": "How do you manufacture quantum computing chips using silicon wafers?", 
    "loop_count": 0
}

final_output = app.invoke(initial_inputs)

print("\n === FINAL APP OUTPUT ===")
print(final_output["generation"])
print("===========================")