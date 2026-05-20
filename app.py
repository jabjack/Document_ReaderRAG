from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter    

from langchain_openai import OpenAIEmbeddings

from langchain_community.vectorstores import Chroma

from langchain_openai import ChatOpenAI

#from langchain.tools.retriever import create_retriever_tool

from langchain_core.tools import create_retriever_tool, tool

from langchain.agents import create_agent

from langchain_core.prompts import ChatPromptTemplate

from langchain.agents import create_agent


from langchain_openai import ChatOpenAI

from langchain.agents import create_agent

from langchain_core.tools import tool
import os

load_dotenv()

#Read the PDF file

loader = PyPDFLoader("gpt4.pdf")

docs = loader.load()

print("PDF Charged")




#chunking

splitter = RecursiveCharacterTextSplitter(

    chunk_size=1000,
    chunk_overlap=200

)

# 1000  tamano de cada pedazo

#divide to the documen

chunks = splitter.split_documents(docs) 


print(f"Chucka creados:" , len(chunks))


# make the Embeddings

embeddings = OpenAIEmbeddings(
    
    model="text-embedding-3-small", openai_api_key=os.getenv("OPENAI_API_KEY")
    
    )



#creo el vector Store

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./database"
)



print("Vector Store creado y persistido")

# semantic search

results = vectorstore.similarity_search("What is the main topic of the document?", k=3)     

#convert retriever

retriever = vectorstore.as_retriever()

retriever_tool = create_retriever_tool(
    retriever,
    "pdf_search",
    "Search information inside the PDF documents"
)


tools = [retriever_tool]

#chain

llm = ChatOpenAI(
    model="gpt-4.1-mini",  
)

#agrego el prompt para el agente

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """
        You are an AI assistant.

        Use the available tools to answer questions.

        If the answer exists in the PDFs, use the retriever tool.
        """),

        ("human", "{input}"),

        ("placeholder", "{agent_scratchpad}")
    ]
)


# creo el agente

agent = create_agent(
    model=llm,
    tools=[retriever_tool],
    system_prompt="""
    You are a helpful PDF assistant.
    """
)

while True:

    question = input("\nAsk something about the PDF: ")

    if question.lower() == "exit":
        break

    response = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": question
            }
        ]
    })

    print("\nAI Response:\n")

    print(response["messages"][-1].content)

#creo la pregunta

response = create_agent({
    "input": "What does the PDF say about GPT-4?"
})



    


