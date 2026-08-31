import os
from operator import itemgetter

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

print("Initializing components...")

embeddings = OpenAIEmbeddings()
llm = ChatOpenAI()

vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:"""
)


def format_docs(docs):
    """Format retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)


# without LCEL
# ===================
def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    However, requires manual step-by-step execution, no built-in streaming support
    No async support without additional code, harder to compose with other chains
    And more verbose and error-prone
    """
    #retrieves the relevant documents
    docs = retriever.invoke(query)

    #formats documents into context string
    context = format_docs(docs)

    #formats the prompt with context and question
    messages = prompt_template.format_messages(context=context, question=query)

    #invokes the LLM with the formatted messages
    response = llm.invoke(messages)

    #returns the content
    return response.content


# using LCEL (LangChain Expression Language) 
# has built-in streaming: chain.stream() works out of the box,
# built-in async: chain.ainvoke() and chain.astream() available,
# batch processing: chain.batch() for multiple inputs,
# ===========================================
def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Easy to chain operations with pipe operator (|), better integration with LangChain's
    type system, less code/more concise and readable, reusable (can be composed with other chains),
    and supports better debugging.
    """
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain


if __name__ == "__main__":
    print("Retrieving...")

    # query
    query = "what is Pinecone in machine learning?"

    
    # without RAG
    # ==========================
    print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    print("=" * 20)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)

   
    # first option: implementation without LCEL
    # ==========================================
    print("\n")
    print("IMPLEMENTATION 1: Without LCEL")
    print("=" * 20)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)

    # second option: implementation with LCEL 
    # ========================================
    print("IMPLEMENTATION 2: With LCEL")
    print("=" * 70)
    print("Why LCEL is better:")
    print("- More concise and declarative")
    print("- Built-in streaming: chain.stream()")
    print("- Built-in async: chain.ainvoke()")
    print("- Easy to compose with other chains")
    print("- Better for production use")
    print("=" * 70)

    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)