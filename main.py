import os
from typing import List
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableBranch
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. INITIALIZATION & VECTOR STORE SETUP
# In a production environment, you would use a directory loader or an external DB.
# For this blueprint, we mock document loading for documentation.
def initialize_vector_store() -> FAISS:
    # Example documentation pages
    raw_docs = [
        Document(
            page_content="Our enterprise API billing tier costs $0.05 per 1k tokens. Invoices are generated on the 1st of every month.",
            metadata={"source": "billing-docs.md"}
        ),
        Document(
            page_content="To authenticate with the API, include the 'Authorization: Bearer <TOKEN>' header in all HTTPS requests. Tokens can be generated in the developer dashboard.",
            metadata={"source": "auth-docs.md"}
        ),
        Document(
            page_content="Rate limits for the standard tier are capped at 60 requests per minute. Enterprise customers can negotiate custom rate limits up to 5000 RPM.",
            metadata={"source": "rate-limits.md"}
        )
    ]
    
    # Clean, chunk-size optimized splitting for documentation
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len
    )
    chunks = text_splitter.split_documents(raw_docs)
    
    # Generate embeddings and store them in an in-memory FAISS database
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


# 2. PROMPT ARCHITECTURE
def create_prompts():
    # Contextualize Question Prompt:
    # If a user asks a follow-up question like "How much does it cost?", this step
    # rewrites it into a standalone question using the chat history.
    contextualize_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )
    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])

    # QA / Synthesis Prompt:
    # Takes the retrieved documentation chunks and the standalone question to answer.
    qa_system_prompt = (
        "You are an expert technical support assistant. Answer the user's question "
        "using ONLY the following pieces of retrieved context. If you do not know the "
        "answer or if it's not explicitly in the context, say 'I cannot find that in the documentation.' "
        "Do not make up facts.\n\n"
        "Context:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ])
    
    return contextualize_prompt, qa_prompt


# 3. CONSTRUCTING THE LCEL PIPELINE
def build_rag_chain():
    # Initialize components
    vector_store = initialize_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    
    contextualize_prompt, qa_prompt = create_prompts()

    # Helper format function
    def format_docs(docs: List[Document]) -> str:
        return "\n\n".join(f"--- From {d.metadata['source']} ---\n{d.page_content}" for d in docs)

    # Sub-chain 1: Standalone Question Generator
    # If there's chat history, use LLM to contextualize. If not, pass the input straight through.
    contextualize_chain = contextualize_prompt | llm | StrOutputParser()
    
    # Conditional logic branch to skip contextualization if chat history is empty
    def route_question(chain_input: dict):
        if chain_input.get("chat_history"):
            return contextualize_chain
        return chain_input["input"]

    # Sub-chain 2: Fully Orchestrated Retrieval & QA
    # We stitch components together using LCEL runnables
    rag_chain = (
        RunnablePassthrough.assign(
            # First, resolve the true query (standalone or original)
            standalone_question=RunnableBranch(
                (lambda x: len(x.get("chat_history", [])) > 0, route_question),
                lambda x: x["input"]
            )
        )
        .assign(
            # Pass the query to the retriever and format documents
            context=lambda x: retriever | format_docs,
        )
        .assign(
            # Generate the final completion
            answer=qa_prompt | llm | StrOutputParser()
        )
    )
    
    return rag_chain


# 4. EXECUTION LOOP WITH STATE MANAGEMENT
if __name__ == "__main__":
    print("Initializing conversational RAG system...")
    chain = build_rag_chain()
    
    # Maintain chat history state in memory using LangChain message structures
    chat_history = []
    
    print("\nChatbot Ready. Type 'exit' to quit.\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ['exit', 'quit']:
            break
            
        if not user_input.strip():
            continue
            
        # Invoke the chain with current input and history state
        response = chain.invoke({
            "input": user_input,
            "chat_history": chat_history
        })
        
        print(f"\nAI: {response['answer']}\n")
        
        # Append interactions to history to preserve multi-turn context
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=response['answer']))
