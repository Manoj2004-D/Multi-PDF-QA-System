from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

load_dotenv()


def get_response(context, question):

    prompt_template = """
You are a helpful AI assistant.

Use the provided context if it contains relevant information.

If the answer is not present in the context, answer using your own knowledge.

Context:
{context}

Question:
{question}

Provide a detailed answer.
"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3
    )

    chain = prompt | model

    response = chain.invoke(
        {
            "context": context,
            "question": question
        }
    )

    return response.content