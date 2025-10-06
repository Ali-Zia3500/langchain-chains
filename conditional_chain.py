from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema.runnable import RunnableParallel,RunnableBranch,RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
from typing import Literal
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGoogleGenerativeAI(
    model = 'Gemini-Flash-2.0',
    api_key = os.getenv
)

parser = StrOutputParser()

class feedback(BaseModel):
    sentiment: Literal['Positive','Negative'] = Field(description='Give the sentiment of the feedback')

parser1 = PydanticOutputParser(feedback)

prompt1 = PromptTemplate(
    template = 'Classify the sentiment of the following feedback text into Positive or Negavtie \n {feed_back} \n {format_instruction}',
    input_variables=['feed_back'],
    partial_variables={'format_instruction':parser1.get_format_instructions()}
)

prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)


classifier_chain = prompt1 | model | parser1

# result = classifier_chain.invoke({'feedback':'This is terrible Phone'}).sentiment

# print(result)

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == 'positive',prompt2 | model | parser),
    (lambda x:x.sentiment == 'negative',prompt3 | model | parser),
    RunnableLambda(lambda x: 'Could not find Sentiment')
)

chain = classifier_chain | branch_chain

result = chain.invoke({'feedback':'This is good phone'})

print(result)

chain.get_graph().print_ascii()

