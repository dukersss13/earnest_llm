from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.messages import AIMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent 
from langchain_core.tools.retriever import create_retriever_tool

from helper.config import MODEL
from langchain_community.document_loaders import RecursiveUrlLoader
from llm.prompts import ncltg_prompt
from helper.utils import setup_openai
import os

from bs4 import XMLParsedAsHTMLWarning
import warnings

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


setup_openai()

llm = ChatOpenAI(model_name=MODEL, temperature=0.0)


class WebQA:
    def __init__(self):
        self.vector_store = self.init_vector_store()
        self.rag_agent = self._init_rag_chain()
        self.chat_history = []

    def init_vector_store(self, url: str="https://ncltg.com"):
        db_path = "/workspaces/earnest_llm/db/ncltg_chroma"

        if os.path.exists(db_path):
            vector_store = Chroma(
            persist_directory=db_path,
            embedding_function=OpenAIEmbeddings()
            )
        else:
            loader = RecursiveUrlLoader(
            url=url,
            max_depth=2,
            prevent_outside=True,
            use_async=True
            )

            documents = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=300
            )

            split_docs = text_splitter.split_documents(documents)
            vector_store = Chroma.from_documents(
            split_docs,
            OpenAIEmbeddings(),
            collection_name="ncltg_docs",
            persist_directory=db_path
            )
            vector_store.persist()

        return vector_store
        
    def _init_rag_chain(self):
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 5})
        self.checkpointer = InMemorySaver()
        
        rag_tool = create_retriever_tool(
            retriever,
            "retrieve_context",
            "Retrieve information from NCLTG knowledge base. Use this for questions about NCLTG content."
        )
        
        tools = [rag_tool]

        return create_agent(
            llm,
            tools,
            middleware=[
                SummarizationMiddleware(
                    model="gpt-4o-mini",
                    trigger=("tokens", 4000),
                    keep=("messages", 20)
                )
            ],
            checkpointer=self.checkpointer,
            system_prompt=ncltg_prompt
        )
    
    def _process_user_input(self, human_message: str) -> str:
        """
        Process user input

        :param human_message: human message
        :return: LLM output
        """
        result = self.rag_agent.invoke({
            "messages": [HumanMessage(content=human_message)]},
            {"configurable": {"thread_id": "1"}
        })
        
        llm_message = result["messages"][-1].content
        self._update_chat_history(human_message, llm_message)

        return llm_message

    def _update_chat_history(self, human_message: str, llm_message: str):
        """
        Update the chat history
        """
        self.chat_history.extend(
            [
            HumanMessage(content=human_message),
            AIMessage(content=llm_message)
            ]
        )

    def ask(self, user_input: str):
        msg = self._process_user_input(user_input)
        
        return msg
