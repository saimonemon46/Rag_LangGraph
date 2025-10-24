import os
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, ToolMessage
from operator import add as add_messages
from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool

from dotenv import load_dotenv

load_dotenv()



llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=os.getenv("Your_Groq_API_Key"),
    temperature = 0
    
)



from langchain_ollama import OllamaEmbeddings
embed = OllamaEmbeddings(model="llama3")



pdf_path = "fff.pdf"



# check if path exists or not 
if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"The file {pdf_path} does not exists.")

pdf_loader = PyPDFLoader(pdf_path)


# check if pdf is loaded properly 
try:
    pages = pdf_loader.load()
    print(f"PDF loaded successfully with {len(pages)} pages.")
    
except Exception as e:
    print(f"Eror loading PDF: {e}")
    raise



## Chunking 
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)



pages_split = text_splitter.split_documents(pages)

## This sets the directory path where your data (e.g., embeddings, 
# vector database, or other persistent info) will be saved on disk.
  
persist_directory =  r"D:\ALL Projects\Proj_AI_Agent\hhh"  
collection_name = "my_pdf_collection"

# Create the directory if it does not exist
if not os.path.exists(persist_directory):
    os.makedirs(persist_directory)
    
    
try:
    vectorstore = Chroma.from_documents(
        documents=pages_split,
        embedding=embed,
        persist_directory=persist_directory,
        collection_name=collection_name
    )
    print("ChromaDB vector store created successfully!")
except Exception as e:
    print(f"Error creating ChromaDB vector store : {str(e)}")
    raise



## Retrieve 
retriever = vectorstore.as_retriever(
    search_type = 'similarity',
    search_kwars = {'k' : 5} # K is the number of chunks to return
)






## Retriever Tool
@tool 
def retriever_tool(query : str) -> str:
    """
    This tool uses the retriever to fetch relevant information based on the query.
    """

    docs = retriever.invoke(query)
    
    if not docs:
        return "No relevant information found in the document."
    
    result = [] #This list will be used to store formatted text from each document.
    # i - index, doc - document
    # enumerate() is a built-in function that adds a counter to an iterable.
    for i, doc in enumerate(docs):
        result.append(f"Document {i+1} : \n {doc.page_content}")
        
    return "\n\n".join(result)




tools = [retriever_tool]

llm = llm.bind_tools(tools)


class AgentState(TypedDict):
    messages : Annotated[Sequence[BaseMessage], add_messages]
    
    
    
def keep_continue(state: AgentState):
    """Check if the last message contains tool calls."""
    result = state['messages'][-1]
    return hasattr(result, 'tool_calls') and len(result.tool_calls) > 0

#hasattr(result, 'tool_calls') → checks if the result object has an attribute called tool_calls



system_prompt = """
You are an intelligent AI assistant who answers questions about online hate speech, counterspeech, and conversation incivility based on the PDF document loaded into your knowledge base.
Use the retriever tool to find relevant sections of the paper to answer questions accurately. You can make multiple calls if needed.
Always provide evidence-based answers and cite the specific parts of the document you use in your responses.
If you need to look up more information before answering a follow-up question, you are allowed to do so.
Your responses should explain the concepts clearly, including definitions of incivility, examples from online conversations, and findings about which types of replies escalate or reduce hatred.
"""



tools_dict = {our_tool.name : our_tool for our_tool in tools} # Creating a dictionary of our tools

# It creates a dictionary called tools_dict where:

# Keys → our_tool.name (the name of the tool)

# Values → our_tool (the tool object itself)



## LLM Agent
def call_llm(state: AgentState) -> AgentState:
    """Function to call the LLM with the current state."""
    messages = list(state['messages'])
    messages = [SystemMessage(content=system_prompt)] + messages
    message = llm.invoke(messages)
    return {'messages' : [message]}


# Retriever Agent
def take_action(state: AgentState) -> AgentState:
    """Execute tool calls from the LLM's response."""
    
    tool_calls = state['messages'][-1].tool_calls
    results = []
    
    for t in tool_calls:
        print(f"Calling Tool: {t['name']} with query: {t['args'].get('query', 'No query provided')}")
        
        if not t['name'] in tools_dict: # Checks if a valid tool is present
            print(f"\nTool: {t['name']} does not exist.")
            result = "Incorrect Tool Name, Please Retry and Select tool from List of Available tools."
        
        else:
            result = tools_dict[t['name']].invoke(t['args'].get('query', ''))
            print(f"Result length: {len(str(result))}")
            

        # Appends the Tool Message
        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))

    print("Tools Execution Complete. Back to the model!")
    return {'messages': results}
        







graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("retriever_agent", take_action)

graph.add_conditional_edges(
    "llm",
    keep_continue,
    {True: "retriever_agent", False: END}
)
graph.add_edge("retriever_agent", "llm")
graph.set_entry_point("llm")

rag_agent = graph.compile()



def running_agent():
    print("\n=== RAG AGENT===")
    
    while True:
        user_input = input("\nWhat is your question: ")
        if user_input.lower() in ['exit', 'quit']:
            break
            
        messages = [HumanMessage(content=user_input)] # converts back to a HumanMessage type

        result = rag_agent.invoke({"messages": messages})
        
        print("\n=== ANSWER ===")
        print(result['messages'][-1].content)


running_agent()
